"""Compare complete daily precipitation emulators using the original V14 holdouts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from rain_donors import HERE, WORK
from rain_reservoir import MODES, daily_projection, observed_weather, prepare
from initial_baseline import fitting_first_year
from region_initialization import apply as initialize, fit_region_gate
from run_initialized_region import INPUT
from run_threshold_weather import (
    CLIMX_INDEX_COLUMNS, COLUMNS, DIMENSIONS, PERIODS, TEST_SCENARIO, TRAIN_SCENARIOS,
    baseline_paths, calendar_layout, digest, equivalent_annual_indices, geography, history_for,
    indices_xclim, matching, Months, projected_calendar, read, record, reference, region_grid,
    safe_workers, sampled_score, tile_files, write_indices,
)
from run_temperature import RAIN
from temperature_check import MonthBlend
from rain_inputs import CACHE, HISTORY

V14 = WORK / "improvement-v14"
PAIRED = V14 / "threshold-validation"
CURRENT = "v14"
LABEL = "tasmin/centered-thresholds+tasmax/threshold-consensus"
SOURCES = ("rain_donors.py", "rain_reservoir.py", "run_rain_reservoir.py")


def latest(case, rows):
    old = reference(case, rows)
    directory = V14 / "threshold-native-v14" if case == TEST_SCENARIO else PAIRED / case
    minima = tile_files(directory, "tasmin-centered-thresholds", rows)
    maxima = tile_files(directory, "tasmax-threshold-consensus", rows)
    thermal = (*COLUMNS["tasmin"], *COLUMNS["tasmax"])
    return xr.merge([old.drop_vars(list(thermal)), minima, maxima], join="exact")[list(CLIMX_INDEX_COLUMNS)]


def tile_run(job, modes, gates, years):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    receipt = tile.output / f"{stem}-check.json"
    paths = {name: tile.output / f"{stem}-{name}.nc" for name in modes}
    if receipt.is_file() and all(path.is_file() for path in paths.values()):
        return read(receipt)
    started = time.monotonic()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    model = prepare(tile, modes)
    members = tile.options[0].members
    initial_fields = fitting_first_year(job, layout, months)
    rows, columns = tile.latitude_slots, tile.longitude_slots
    init_sources = {name: np.load(INPUT / f"{name}-2015.npy", mmap_mode="r")[:, :, rows[:, None], columns]
                    for name in tile.training}
    groups = region_grid()[0][rows[:, None], columns]
    initial = {first: initialize(fields, first, init_sources, gates, groups, members)["pr"]
               for first, fields in initial_fields.items()}
    del initial_fields
    training = time.monotonic() - started
    indices_xclim._PERCENTILE_CACHE.clear()
    climate = history_for(tile)[["pr"]]
    coordinates = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    total = {}
    for first in range(0, members, tile.batch):
        first_year = initial.pop(first)
        for name in modes:
            raw = daily_projection(model, name, first, len(first_year), layout, blend)
            raw[:, :365] = first_year
            if not np.isfinite(raw).all() or raw.min() < 0.:
                raise ValueError(f"Unphysical precipitation in {name} {tile.target} row {tile.first_row}")
            fields = xr.Dataset({"pr": (DIMENSIONS, raw)}, coords=coordinates)
            results = equivalent_annual_indices(fields, climate, group_years=years, columns=RAIN)
            subtotal = results.fillna(0).astype(np.float64).sum("realization")
            total[name] = total[name] + subtotal if name in total else subtotal
    control = latest(tile.target, [tile.first_row])[list(RAIN)].isel(time=[0])
    for name, path in paths.items():
        estimate = (total[name] / members).astype(np.float32).transpose("time", "lat", "lon")
        xr.testing.assert_equal(estimate.isel(time=[0]), control)
        write_indices(estimate[list(RAIN)], path)
    record_data = {"target": tile.target, "row": tile.first_row, "training": list(tile.training), "members": members,
                   "exact_v14_initialization": True, "historical_years": sum(name == HISTORY for name, _ in model.entries),
                   "donors": [[name, year] for name, year in model.entries],
                   "index_years": years, "fit_seconds": training, "seconds": time.monotonic() - started}
    record(receipt, record_data)
    return record_data


def compare(case, config, output, modes, partial):
    rows = config["tile_rows"]
    a, b, land, _, num_regions = geography(config)
    old = latest(case, rows)
    truth = tile_files(baseline_paths(case)[-1], "truth", rows)
    models = {CURRENT: old}
    for mode in modes:
        rain = tile_files(output, mode, rows)
        xr.testing.assert_equal(rain.isel(time=[0]), old[list(RAIN)].isel(time=[0]))
        models[mode] = xr.merge([old.drop_vars(list(RAIN)), rain], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    official = read(PAIRED / "official-score-replay.json")["folds"][case]
    result = {}
    for first, stop in PERIODS:
        tag = f"{first}-{stop}"
        period = slice(f"{first}-01-01", f"{stop}-01-01")
        values = {mode: sampled_score(truth.sel(time=period), estimate.sel(time=period), a, b)
                  for mode, estimate in models.items()}
        if not partial:
            expected = official[tag][LABEL]
            np.testing.assert_allclose([values[CURRENT][col] for col in expected], list(expected.values()), atol=1.e-8, rtol=0.)
            if land.sum() != 1746 or num_regions != 46:
                raise ValueError("The V14 comparison must use the same sample and regions")
        result[tag] = values
        print(case, tag, {name: {key: round(value[key] - values[CURRENT][key], 8) for key in (*RAIN, "nNSE")}
                          for name, value in values.items()}, flush=True)
    return {"scores": result, "land_cells": int(land.sum()), "regions": num_regions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO, "validate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--index-years", type=int, default=20)
    args = parser.parse_args()
    if args.workers < 1 or args.index_years < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("Use positive worker and year counts, and distinct variants")
    cases = TRAIN_SCENARIOS if args.case == "validate" else (args.case,)
    configs, paths, groups, gates = {}, {}, {}, {}
    staged_history = observed_weather()
    archived = read(PAIRED / "run.json")["configuration"]
    for case in cases:
        path = (args.out / case if args.case == "validate" else args.out).resolve()
        path.mkdir(exist_ok=True, parents=True)
        jobs, config = matching(case, path, args.rows, (), args.index_years, [])
        if case != TEST_SCENARIO:
            similar = ("train", "latitude_indices", "longitude_indices", "members", "release", "model_sources")
            if any(config[key] != archived[case][key] for key in similar):
                raise ValueError(f"{case} is no longer paired to V14")
        sources = {name: read(CACHE / name / "source.json") for name in (HISTORY, *config["train"])}
        if (case in sources or staged_history["release"] != config["release"]
                or any(source["release"] != config["release"] for source in sources.values())):
            raise ValueError("Expected only the organizer's allowed training datasets")
        config.update(rain_donor_archive=staged_history, monthly_archives=sources, reservoir_modes=list(args.modes),
                      reservoir_sources={name: digest(HERE / name) for name in SOURCES},
                      v14_validation_sha256=digest(PAIRED / "run.json"))
        manifest = path / "configuration.json"
        if manifest.is_file() and read(manifest) != config:
            raise ValueError(f"{case} output contains files from a different experiment")
        record(manifest, config)
        gates[case] = fit_region_gate(tuple(config["train"]), INPUT)
        configs[case], paths[case], groups[case] = config, path, jobs
    jobs = [job for block in zip(*groups.values(), strict=True) for job in block]
    start = time.monotonic()
    workers = safe_workers(args.workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        work = [executor.submit(tile_run, job, tuple(args.modes), gates[job.core.target], args.index_years)
                for job in jobs]
        for count, finished in enumerate(as_completed(work), 1):
            print(f"{count}/{len(work)}", finished.result(), flush=True)
    evaluations = {case: compare(case, configs[case], paths[case], args.modes, args.rows is not None)
                   for case in cases if case != TEST_SCENARIO}
    record(args.out / "run.json", {"folds": evaluations, "configuration": configs, "workers": workers,
                                  "elapsed_seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
