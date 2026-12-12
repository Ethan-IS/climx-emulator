"""Compare autoregressive wet and dry spells with the V12 rainfall emulator."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import multiprocessing
import time

import numpy as np
import xarray as xr

from run_quantile import HERE, HISTORY, V12, baseline, digest, matching, record
from spell_weather import LABEL, fit, forecast
from rain_inputs import CACHE
from run_v11 import (
    CLIMX_INDEX_COLUMNS, DIMENSIONS, Months, RAIN, TEST_SCENARIO, TRAIN_SCENARIOS, baseline_paths,
    calendar_layout, equivalent_annual_indices, history_for, indices_xclim, projected_calendar, read,
    safe_workers, tile_files, write_indices,
)
from climx_native import sampled_score as official_score
from prepare_v7 import region_grid
from region_initialization import fit_region_gate
from run_native_v10 import INPUT
from start_state import FIELDS, LEAD_DAYS
from temperature_check import MonthBlend


def same_initialization(cases, gates, members, first, batch):
    member = np.arange(first, min(first + batch, members))
    source = member % len(cases)
    fraction = ((member + .5) / members + .38196601125 * source) % 1.
    observations = np.stack([cases[i] for i in source])
    return observations, fraction[:, None, None, None] < gates[None, ...]


def run_tile(job, gates, index_years, conserve_intensity=False):
    from conserve_intensity import LABEL as CONSERVED, fit_intensity
    label = CONSERVED if conserve_intensity else LABEL
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    path = tile.output / f"{stem}-{label}.nc"
    receipt = tile.output / f"{stem}-check.json"
    if path.is_file() and receipt.is_file():
        return read(receipt)
    started = time.monotonic()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    blend = MonthBlend.create(Months.from_calendar(layout[0], layout[2]))
    climate = fit(tile)
    if conserve_intensity:
        climate = fit_intensity(tile, climate)
    rows, cols = tile.latitude_slots, tile.longitude_slots
    index = FIELDS.index("pr")
    cases = [np.load(INPUT / f"{case}-2015.npy", mmap_mode="r")[index][:, rows[:, None], cols]
             for case in tile.training]
    zones = region_grid()[0][rows[:, None], cols]
    learned = time.monotonic() - started
    indices_xclim._PERCENTILE_CACHE.clear()
    historic = history_for(tile)
    members = tile.options[0].members
    coordinates = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    total = None
    for first in range(0, members, tile.batch):
        observed, initialized = same_initialization(cases, gates[index, :, :LEAD_DAYS].T[:, zones],
                                                    members, first, tile.batch)
        rain = forecast(tile, climate, layout, blend, first, observed, initialized)
        daily = xr.Dataset({"pr": (DIMENSIONS, rain)}, coords=coordinates)
        yearly = equivalent_annual_indices(daily, historic, group_years=index_years, columns=RAIN)
        tally = yearly.fillna(0).astype(np.float64).sum("realization")
        total = tally if first == 0 else total + tally
    averaged = (total / members).astype(np.float32)[list(RAIN)]
    write_indices(averaged.transpose("time", "lat", "lon"), path)
    item = {"row": tile.first_row, "training": list(tile.training), "target": tile.target, "members": members,
            "index_years": index_years, "fit_seconds": learned, "seconds": time.monotonic() - started}
    record(receipt, item)
    return item


def evaluate(case, folder, config, partial, label=LABEL):
    rows = config["tile_rows"]
    grid = tuple(np.asarray(config[name]) for name in ("used_latitude_indices", "longitude_indices"))
    rainfall = tile_files(folder, label, rows)
    old = baseline(case, rows)
    truth = tile_files(baseline_paths(case)[-1], "truth", rows)
    estimated = xr.merge([old.drop_vars(list(RAIN)), rainfall], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    from run_temperature import sampled_score
    score = sampled_score if partial else official_score
    initial = score(truth, old, *grid)
    if not partial:
        verified = read(V12 / "paired-validation.json")["scores"][case]["wet-season"]
        np.testing.assert_allclose([initial[name] for name in initial], [verified[name] for name in initial],
                                   atol=3.e-10, rtol=0.)
    improved = score(truth, estimated, *grid)
    print(case, label, {name: improved[name] - initial[name] for name in (*RAIN, "nNSE")}, flush=True)
    late = dict(time=slice(1, None))
    without_initialization = {name: sampled_score(truth.isel(**late), model.isel(**late), *grid)
                              for name, model in (("v12", old), (label, estimated))}
    for result in (initial, improved, *without_initialization.values()):
        result["rain_average"] = float(np.mean([result[name] for name in RAIN]))
    return {"v12": initial, label: improved, "2016-2100": without_initialization}


def main():
    from conserve_intensity import LABEL as CONSERVED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO, "validate"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--index-years", type=int)
    parser.add_argument("--conserve-wet-intensity", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count")
    names = TRAIN_SCENARIOS if args.case == "validate" else (args.case,)
    label = CONSERVED if args.conserve_wet_intensity else LABEL
    folders, settings, runs, gates = {}, {}, {}, {}
    for case in names:
        folder = (args.out / case if args.case == "validate" else args.out).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        jobs, config = matching(case, folder, args.rows)
        config["index_years_used"] = args.index_years or config["index_years"]
        config["rain_generator"] = label
        config["daily_quantile_sources"] = {name: value for name, value in config["daily_quantile_sources"].items()
                                            if name.endswith("/pr")}
        config["monthly_transition_sources"] = {name: read(CACHE / name / "source.json")
                                                for name in (HISTORY, *config["train"])}
        if any(item["case"] == case or item["release"] != config["release"]
               for item in config["monthly_transition_sources"].values()):
            raise ValueError("Invalid precipitation calibration source")
        sources = ("spell_weather.py", "run_spell_weather.py")
        if args.conserve_wet_intensity:
            sources += ("conserve_intensity.py",)
        config["code_sha256"].update({name: digest(HERE / name) for name in sources})
        seal = folder / "configuration.json"
        if seal.is_file() and read(seal) != config:
            raise ValueError("Stored rain tiles belong to a different experiment")
        record(seal, config)
        folders[case], settings[case], runs[case] = folder, config, jobs
        gates[case] = fit_region_gate(jobs[0].core.training, INPUT)
    started = time.monotonic()
    dispatch = [job for jobs in zip(*runs.values(), strict=True) for job in jobs]
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        queue = [pool.submit(run_tile, job, gates[job.core.target], settings[job.core.target]["index_years_used"],
                             args.conserve_wet_intensity)
                 for job in dispatch]
        for count, completed in enumerate(as_completed(queue), 1):
            print(count, "/", len(queue), completed.result(), flush=True)
    scorecard = {case: evaluate(case, folders[case], settings[case], args.rows is not None, label)
                 for case in names if case != TEST_SCENARIO}
    record(args.out / "run.json", {"configuration": settings, "scores": scorecard,
                                  "elapsed_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
