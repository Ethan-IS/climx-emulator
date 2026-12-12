"""Calibrate the V7 daily rain ensemble with a joint precipitation loss."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from run_temperature import (
    ADDITIONAL_HOLDOUT, DIMENSIONS, HERE, Months, RAIN, TEST_SCENARIO, THERMAL_COLUMNS, TRAIN_SCENARIOS,
    V8, WORK, baseline_paths, calendar_layout, equivalent_annual_indices, history_for, indices_xclim,
    matched_jobs, projected_calendar, read, safe_workers, sampled_score, skill_summary, tile_files, write_indices,
    write_json,
)
from run_v9 import rain_baseline, base_parameters
from calibrate_spells import adjust as v7_adjust
from rain_spells import seasons
from joint_rain import MODE, REGULARIZED, alter, fit_loss, fit_transform, forecast_summary

MODES = (MODE, REGULARIZED)
CODE = ("joint_rain.py", "run_rain.py", "joint_temperature.py", "run_temperature.py")


def tile_run(job, modes, replay):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    paths = {mode: tile.output / f"{stem}-{mode}.nc" for mode in modes}
    receipt = tile.output / f"{stem}-check.json"
    if receipt.is_file() and all(path.is_file() for path in paths.values()):
        return read(receipt)
    start = time.monotonic()
    indices_xclim._PERCENTILE_CACHE.clear()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    groups = seasons(layout[2])
    slots = layout[0] * 4 + groups
    history = history_for(tile)
    target = fit_loss(tile, history)
    baseline = rain_baseline(job, layout, months)
    v7 = base_parameters(job, baseline, slots, None if tile.target == ADDITIONAL_HOLDOUT else job.reference)
    count = tile.options[0].members
    batches = range(0, count, tile.batch)
    moments = derivative = None
    for first in batches:
        rain = v7_adjust(baseline(first), slots, v7, 1., 1.)
        m, d = forecast_summary(target, rain)
        if moments is None:
            moments, derivative = m, d
        else:
            moments += m
            derivative += d
    fitted = {mode: fit_transform(target, moments / count, derivative / count, mode) for mode in modes}
    fit_seconds = time.monotonic() - start
    coords = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    base = "v7"
    names = (*modes, base) if replay else modes
    totals = {}
    for first in batches:
        rain = v7_adjust(baseline(first), slots, v7, 1., 1.)
        for mode in names:
            weather = rain if mode == base else alter(rain, target, fitted[mode], months, groups)
            if not np.isfinite(weather).all() or np.min(weather) < 0.:
                raise ValueError(f"{mode} generated invalid precipitation")
            daily = xr.Dataset({"pr": (DIMENSIONS, weather)}, coords=coords)
            annual = equivalent_annual_indices(daily, history, group_years=tile.index_years, columns=RAIN)
            batch = annual.fillna(0).astype(np.float64).sum("realization")
            totals[mode] = batch if mode not in totals else totals[mode] + batch
    for mode, total in totals.items():
        forecast = (total / count).astype(np.float32)
        if mode == base:
            folder, name = baseline_paths(tile.target)[1] if tile.target != TEST_SCENARIO else (job.reference, base)
            with xr.open_dataset(folder / f"{stem}-{name}.nc") as expected:
                xr.testing.assert_equal(forecast[list(RAIN)], expected[list(RAIN)])
        else:
            write_indices(forecast, paths[mode])
    result = {
        "row": tile.first_row, "exact_baseline_rain_replay": replay, "training": list(tile.training),
        "fit_seconds": fit_seconds, "seconds": time.monotonic() - start,
        "mean_absolute_daily_parameters": {
            mode: np.abs(value).mean(axis=(0, 1, 2, 3)).tolist() for mode, value in fitted.items()
        },
    }
    write_json(receipt, result)
    return result


def evaluate(output, config, modes):
    case = config["target"]
    rows = config["tile_rows"]
    temperature, (rain, rain_base), truth = baseline_paths(case)
    observed = tile_files(truth, "truth", rows)
    thermal = tile_files(temperature, V8, rows)[list(THERMAL_COLUMNS)]
    reference_rain = tile_files(rain, rain_base, rows)[list(RAIN)]
    coordinates = np.asarray(config["used_latitude_indices"]), np.asarray(config["longitude_indices"])
    choices = {"v8": reference_rain}
    choices.update({mode: tile_files(output, mode, rows)[list(RAIN)] for mode in modes})
    result = {}
    for mode, precipitation in choices.items():
        fields = xr.merge([thermal, precipitation], join="exact")
        result[mode] = sampled_score(observed, fields, *coordinates)
        print(f"{case} {mode}: {skill_summary(result[mode])}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--replay-rows", nargs="*", type=int, default=[])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out.resolve()
    jobs, config = matched_jobs(args.target, output, rows=args.rows)
    config.update(
        modes=args.modes,
        used_latitude_indices=np.concatenate([job.core.latitude_slots for job in jobs]).tolist(),
        new_sources={name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in CODE},
    )
    manifest = output / "configuration.json"
    if manifest.is_file() and read(manifest) != config:
        raise ValueError("Existing output belongs to another experiment")
    write_json(manifest, config)
    began = time.monotonic()
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(tile_run, job, tuple(args.modes), job.core.first_row in args.replay_rows)
                   for job in jobs]
        for number, future in enumerate(as_completed(pending), 1):
            print(f"{args.target} rain {number}/{len(jobs)} {future.result()}", flush=True)
    scores = {} if args.target == TEST_SCENARIO else evaluate(output, config, args.modes)
    write_json(output / "run.json", {"configuration": config, "scores": scores,
                                     "elapsed_seconds": time.monotonic() - began})


if __name__ == "__main__":
    main()
