"""Evaluate a balanced climate weather ensemble through official ClimX indices."""
from __future__ import annotations

import argparse
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from run_temperature import (
    CLIMX_INDEX_COLUMNS, DIMENSIONS, HERE, Months, RAIN, TEST_SCENARIO, THERMAL_COLUMNS, TRAIN_SCENARIOS,
    V8, baseline_paths, calendar_layout, equivalent_annual_indices, history_for, indices_xclim, matched_jobs,
    projected_calendar, read, safe_workers, sampled_score, skill_summary, tile_files, write_indices, write_json,
)
from run_v7 import baseline
from run_v9 import base_parameters
from history_temperature import daily_shifts
from calibrate_spells import adjust
from rain_spells import seasons
from temperature_check import MonthBlend
from balanced_members import fit_plan, training_features
from prepare_v3 import DONOR_YEARS, YEARS

MODE = "weather-balanced"


def run_tile(job):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    ready = tile.output / f"{stem}-{MODE}.nc"
    receipt = tile.output / f"{stem}-check.json"
    if ready.is_file() and receipt.is_file():
        return read(receipt)
    began = time.monotonic()
    indices_xclim._PERCENTILE_CACHE.clear()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    slots = layout[0] * 4 + seasons(layout[2])
    blend = MonthBlend.create(months)
    history = history_for(tile)
    weather = baseline(job, layout, months)
    calibration = base_parameters(job, lambda first: weather(first, only_rain=True)["pr"], slots, None)
    pattern = daily_shifts(tile)[V8]
    fit_time = time.monotonic() - began
    coords = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    total = None
    members = tile.options[0].members
    for first in range(0, members, tile.batch):
        daily = weather(first)
        daily["pr"] = adjust(daily["pr"], slots, calibration, 1., 1.)
        for start in range(0, len(calendar), 730):
            dates = slice(start, start + 730)
            for field, change in pattern.items():
                daily[field][:, dates] += blend.apply(change, dates)
        np.minimum(daily["tasmin"], daily["tas"], out=daily["tasmin"])
        np.maximum(daily["tasmax"], daily["tas"], out=daily["tasmax"])
        if not all(np.isfinite(value).all() for value in daily.values()) or np.min(daily["pr"]) < 0.:
            raise ValueError("Invalid daily balanced-ensemble weather")
        sample = xr.Dataset({field: (DIMENSIONS, value) for field, value in daily.items()}, coords=coords)
        annual = equivalent_annual_indices(sample, history, group_years=tile.index_years)
        partial = annual.fillna(0).astype(np.float64).sum("realization")
        total = partial if total is None else total + partial
    write_indices((total / members).astype(np.float32)[list(CLIMX_INDEX_COLUMNS)], ready)
    item = {"row": tile.first_row, "fit_seconds": fit_time, "seconds": time.monotonic() - began,
            "training": list(tile.training)}
    write_json(receipt, item)
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out.resolve()
    jobs, config = matched_jobs(args.target, output, rows=args.rows)
    tile = jobs[0].core
    descriptors = training_features(tile.training, tile.state.training_years[DONOR_YEARS - YEARS[0]])
    plan, record = fit_plan(tile, descriptors)
    plan_id = tile.options[0].name
    jobs = [replace(job, core=replace(job.core, plans={plan_id: plan}), full_weather=True) for job in jobs]
    config.update(
        modes=[MODE], weather_selection=record,
        used_latitude_indices=np.concatenate([job.core.latitude_slots for job in jobs]).tolist(),
        new_sources={name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                     for name in ("balanced_members.py", "run_balanced.py")},
    )
    manifest = output / "configuration.json"
    if manifest.is_file() and read(manifest) != config:
        raise ValueError("Existing results belong to another balanced donor ensemble")
    write_json(manifest, config)
    print(args.target, {key: value for key, value in record.items() if key != "selected"}, flush=True)
    began = time.monotonic()
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(run_tile, job) for job in jobs]
        for count, item in enumerate(as_completed(pending), 1):
            print(f"{args.target} balanced {count}/{len(jobs)} {item.result()}", flush=True)
    result = {}
    if args.target != TEST_SCENARIO:
        rows = config["tile_rows"]
        thermal, (rain, rain_name), truth = baseline_paths(args.target)
        base = xr.merge([tile_files(thermal, V8, rows)[list(THERMAL_COLUMNS)],
                         tile_files(rain, rain_name, rows)[list(RAIN)]], join="exact")
        observed = tile_files(truth, "truth", rows)
        forecast = tile_files(output, MODE, rows)
        grid = np.asarray(config["used_latitude_indices"]), np.asarray(config["longitude_indices"])
        result = {mode: sampled_score(observed, data, *grid) for mode, data in (("v8", base), (MODE, forecast))}
        for name, metrics in result.items():
            print(args.target, name, skill_summary(metrics), flush=True)
    write_json(output / "run.json", {"configuration": config, "scores": result,
                                     "elapsed_seconds": time.monotonic() - began})


if __name__ == "__main__":
    main()
