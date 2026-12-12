"""Evaluate V14 nightly weather against exactly matched V13 holdouts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from night_regimes_archive import CACHE, HERE, WORK
from night_regimes import FEATURES, MODES, alter, expected_regimes, observe, solve
from prepare_v7 import region_grid
from regional_temperature import ANCHORS, ANCHOR_DAYS
from run_night_v13 import COLUMNS, PERIODS, geography, matching as paired
from run_night_v13 import fit as fit_v13
from run_quantile import baseline, digest, record
from run_temperature import sampled_score
from run_v11 import (
    CLIMX_INDEX_COLUMNS, DIMENSIONS, Months, TEST_SCENARIO, TRAIN_SCENARIOS, baseline_paths, calendar_layout,
    equivalent_annual_indices, history_for, indices_xclim, projected_calendar, read, safe_workers,
    tile_files, write_indices,
)
from temperature_check import MonthBlend
from weather_statistics import HISTORY
from night_targets import generate as previous_nights

V13 = WORK / "improvement-v13"
CONTROL = "v13"
V13_MODEL = "night-independent-cold-tail"
SOURCES = ("night_regimes_archive.py", "night_regimes.py", "run_regimes.py")
INDICES = ("FD", "TR", "TNn", "CSDI")


def reference_dir(case):
    return V13 / ("night-native-v13" if case == TEST_SCENARIO else f"night-cold-validation/{case}")


def reference(case, rows):
    older = baseline(case, rows)
    v13 = tile_files(reference_dir(case), V13_MODEL, rows)
    return xr.merge([older.drop_vars(list(COLUMNS)), v13], join="exact")[list(CLIMX_INDEX_COLUMNS)]


def matching(case, folder, rows, modes, index_years, replay_rows):
    jobs, config = paired(case, folder, rows, (V13_MODEL,), index_years, replay_rows)
    index = reference_dir(case) / "configuration.json"
    prior = read(index)
    identical = ("release", "train", "donor_sources", "members", "batch", "latitude_indices", "longitude_indices",
                 "model_sources", "daily_projection", "night_training_sources", "cold_temperature_sources")
    if any(config[key] != prior[key] for key in identical) or not set(config["tile_rows"]).issubset(prior["tile_rows"]):
        raise ValueError(f"{case} does not match V13's training and geometry")
    sources = {name: read(CACHE / name / "source.json") for name in (HISTORY, *config["train"])}
    if case in sources or any(name != meta["case"] or config["release"] != meta["release"]
                              for name, meta in sources.items()):
        raise ValueError("The new daily-weather summaries must use the same authorized training split")
    config.update(modes=list(modes), regime_sources=sources, input_v13_sha256=digest(index),
                  new_sources={name: digest(HERE / name) for name in SOURCES})
    return jobs, config


def fit(job, layout, months, blend, modes):
    tile = job.core
    zones = region_grid()[0][tile.latitude_slots[:, None], tile.longitude_slots]
    goal = expected_regimes(tile, zones)
    weather, original, pivot, _ = fit_v13(job, layout, months, blend, (V13_MODEL,))

    def base(first, dates):
        fields = weather(first, dates)
        values = previous_nights(fields, original[V13_MODEL], pivot, blend, dates)
        return values, fields["tas"]

    stats = np.zeros((*goal.warm.shape, FEATURES), dtype=np.float64)
    members = tile.options[0].members
    for first in range(0, members, tile.batch):
        minimum, _ = base(first, ANCHOR_DAYS)
        stats += observe(minimum, goal)
    corrections, cold = solve(tile, goal, stats / members, modes)
    return base, corrections, cold


def run_tile(job, modes, group_years, verify_replay):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    paths = {name: tile.output / f"{stem}-{name}.nc" for name in modes}
    receipt = tile.output / f"{stem}-check.json"
    if receipt.is_file() and all(path.is_file() for path in paths.values()):
        return read(receipt)
    started = time.monotonic()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    generate, coefficients, pivot = fit(job, layout, months, blend, modes)
    training_seconds = time.monotonic() - started
    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)[["tasmin"]]
    dates = np.arange(365, len(calendar))
    coordinates = {"time": calendar.values[dates], "lat": tile.latitude, "lon": tile.longitude}
    starts = months.starts[12:] - 365
    ends = np.r_[starts[1:], len(dates)]
    first_day = np.repeat(starts, ends - starts)
    last_day = np.repeat(ends, ends - starts)
    members = tile.options[0].members
    accumulated = {}

    def measure(name, daily):
        ds = xr.Dataset({"tasmin": (DIMENSIONS, daily)}, coords=coordinates)
        annual = equivalent_annual_indices(ds, history, group_years=group_years, columns=COLUMNS)
        total = annual.fillna(0).astype(np.float64).sum("realization")
        accumulated[name] = total + accumulated[name] if name in accumulated else total

    for first in range(0, members, tile.batch):
        original, mean = generate(first, dates)
        if verify_replay:
            measure(CONTROL, original)
        for name in modes:
            daily = alter(original, mean, coefficients[name], pivot, blend, dates, first_day, last_day, name)
            if not np.isfinite(daily).all() or np.any(daily > mean):
                raise ValueError(f"Invalid {name} minimum temperatures for {tile.target}")
            measure(name, daily)
    official_v13 = tile_files(reference_dir(tile.target), V13_MODEL, [tile.first_row])[list(COLUMNS)]
    if verify_replay:
        rechecked = (accumulated.pop(CONTROL) / members).astype(np.float32).transpose("time", "lat", "lon")
        xr.testing.assert_equal(rechecked, official_v13.isel(time=slice(1, None)))
    for name, path in paths.items():
        newer = (accumulated[name] / members).astype(np.float32)
        estimate = xr.concat([official_v13.isel(time=[0]), newer], dim="time").transpose("time", "lat", "lon")
        write_indices(estimate[list(COLUMNS)], path)
    item = {"target": tile.target, "training": list(tile.training), "row": tile.first_row, "members": members,
            "exact_v13_replay": verify_replay, "fit_seconds": training_seconds,
            "seconds": time.monotonic() - started, "index_years_used": group_years,
            "mean_absolute_parameter_kelvin": {name: np.abs(coef).mean(axis=(0, 1)).tolist()
                                               for name, coef in coefficients.items()}}
    record(receipt, item)
    return item


def compare(case, settings, folder, modes, partial):
    starts = settings["tile_rows"]
    latitude, longitude, land, weights, regions = geography(settings)
    truth = tile_files(baseline_paths(case)[-1], "truth", starts)
    before = reference(case, starts)
    forecasts = {CONTROL: before}
    for mode in modes:
        daily_indices = tile_files(folder, mode, starts)
        xr.testing.assert_equal(daily_indices.isel(time=[0]), before[list(COLUMNS)].isel(time=[0]))
        forecasts[mode] = xr.merge([before.drop_vars(list(COLUMNS)), daily_indices], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    if not partial and (land.sum() != 1746 or regions != 46):
        raise ValueError(f"{case} has a different grid from V13")
    verified = read(V13 / "night-cold-validation/run.json")["folds"][case]["scores"]
    result, error = {}, {}
    for first, last in PERIODS:
        period = f"{first}-{last}"
        date = slice(f"{first}-01-01", f"{last}-01-01")
        actual = truth.sel(time=date)
        result[period], error[period] = {}, {}
        for name, predicted in forecasts.items():
            estimated = predicted.sel(time=date)
            result[period][name] = sampled_score(actual, estimated, latitude, longitude)
            error[period][name] = {
                code: float(np.sum(np.abs(estimated[code].values - actual[code].values)[:, land].mean(axis=0) * weights))
                for code in INDICES
            }
        if not partial:
            previous = verified[period][V13_MODEL]
            np.testing.assert_allclose([result[period][CONTROL][code] for code in previous],
                                       list(previous.values()), rtol=0., atol=1.e-8)
        print(case, period, {name: {code: values[code] for code in (*INDICES, "nNSE")}
                            for name, values in result[period].items()}, flush=True)
    return {"scores": result, "mean_absolute_error": error, "land_cells": int(land.sum()), "regions": regions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO, "validate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--index-years", type=int, default=85)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--replay-rows", type=int, nargs="*", default=[])
    args = parser.parse_args()
    if args.workers < 1 or args.index_years < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("Use positive worker and year counts and distinct methods")
    cases = TRAIN_SCENARIOS if args.case == "validate" else (args.case,)
    outputs, configs, tasks = {}, {}, {}
    for case in cases:
        folder = (args.out / case if args.case == "validate" else args.out).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        jobs, settings = matching(case, folder, args.rows, args.modes, args.index_years, args.replay_rows)
        manifest = folder / "configuration.json"
        if manifest.is_file() and read(manifest) != settings:
            raise ValueError("This folder contains incompatible weather output")
        record(manifest, settings)
        outputs[case], configs[case], tasks[case] = folder, settings, jobs
    dispatch = [job for group in zip(*tasks.values(), strict=True) for job in group]
    started = time.monotonic()
    workers = safe_workers(args.workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(run_tile, job, tuple(args.modes), args.index_years, job.core.first_row in args.replay_rows)
                   for job in dispatch]
        for index, future in enumerate(as_completed(pending), 1):
            print(f"{index}/{len(dispatch)}", future.result(), flush=True)
    scores = {case: compare(case, configs[case], outputs[case], args.modes, args.rows is not None)
              for case in cases if case != TEST_SCENARIO}
    record(args.out / "run.json", {"configuration": configs, "folds": scores, "workers": workers,
                                  "elapsed_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
