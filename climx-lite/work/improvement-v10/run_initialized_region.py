"""Replay first-year initialization against matched daily weather and official indices."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing
import time

import numpy as np
import xarray as xr

from run_temperature import (
    ADDITIONAL_HOLDOUT, CLIMX_INDEX_COLUMNS, DIMENSIONS, HERE, Months, RAIN, TEST_SCENARIO, THERMAL_COLUMNS,
    TRAIN_SCENARIOS, V8, WORK, baseline_paths, calendar_layout, equivalent_annual_indices, historical_weather,
    history_for, indices_xclim, matched_jobs, projected_calendar, read, safe_workers, sampled_score,
    skill_summary, tile_files, write_indices, write_json,
)
from run_v9 import rain_baseline, base_parameters
from calibrate_spells import adjust
from rain_spells import seasons
from start_state import stage_source
from region_initialization import apply, fit_region_gate
from prepare_v7 import region_grid
from start_state import LEAD_DAYS, FIELDS
from initial_baseline import fitting_first_year

MODE = "initialized-region"
INPUT = HERE / "start-weather"


def run_tile(job, gates, replay, slow):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    path = tile.output / f"{stem}-{MODE}.nc"
    receipt = tile.output / f"{stem}-check.json"
    if path.is_file() and receipt.is_file():
        return read(receipt)
    start = time.monotonic()
    indices_xclim._PERCENTILE_CACHE.clear()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    historical = history_for(tile)
    selection = region_grid()[0][tile.latitude_slots[:, None], tile.longitude_slots]
    bank = {case: np.load(INPUT / f"{case}-2015.npy", mmap_mode="r")[:, :, tile.latitude_slots[:, None], tile.longitude_slots]
            for case in tile.training}
    if slow:
        thermal = historical_weather(job, layout, months)
        raw_rain = rain_baseline(job, layout, months)
        rain_slots = layout[0] * 4 + seasons(layout[2])
        rain_fit = base_parameters(job, raw_rain, rain_slots,
                                   None if tile.target == ADDITIONAL_HOLDOUT else job.reference)
    else:
        baseline = fitting_first_year(job, layout, months)
    params_seconds = time.monotonic() - start
    year = slice(0, 365)
    coordinates = {"time": calendar.values[year], "lat": tile.latitude, "lon": tile.longitude}
    count = tile.options[0].members
    totals = {}
    for first in range(0, count, tile.batch):
        if slow:
            _, thermal_fields = next(thermal(first, (V8,)))
            weather = {field: values[:, year].copy() for field, values in thermal_fields.items()}
            rain = raw_rain(first)[:, :367].copy()
            weather["pr"] = adjust(rain, rain_slots[:367], rain_fit, 1., 1.)[:, year].copy()
        else:
            weather = baseline.pop(first)
        changed = apply(weather, first, bank, gates, selection, count)
        for mode, sample in (("base", weather), (MODE, changed)) if replay else ((MODE, changed),):
            daily = xr.Dataset({field: (DIMENSIONS, value) for field, value in sample.items()}, coords=coordinates)
            annual = equivalent_annual_indices(daily, historical)
            subtotal = annual.fillna(0).astype(np.float64).sum("realization")
            totals[mode] = subtotal if mode not in totals else totals[mode] + subtotal
    if tile.target == TEST_SCENARIO:
        references = WORK / "improvement-v8" / "native-temperature", (job.reference, "v7")
    else:
        references = baseline_paths(tile.target)[:2]
    thermal_dir, (rain_dir, rain_name) = references
    with xr.open_dataset(thermal_dir / f"{stem}-{V8}.nc") as prev_thermal, \
            xr.open_dataset(rain_dir / f"{stem}-{rain_name}.nc") as prev_rain:
        base = xr.merge([prev_thermal[list(THERMAL_COLUMNS)], prev_rain[list(RAIN)]], join="exact")
        if replay:
            xr.testing.assert_equal(base.isel(time=[0])[list(CLIMX_INDEX_COLUMNS)],
                                    (totals["base"] / count).astype(np.float32)[list(CLIMX_INDEX_COLUMNS)])
        updated = (totals[MODE] / count).astype(np.float32)[list(CLIMX_INDEX_COLUMNS)]
        complete = xr.concat([updated, base.isel(time=slice(1, None))[list(CLIMX_INDEX_COLUMNS)]],
                             dim="time").transpose("time", "lat", "lon")
        write_indices(complete, path)
    record = {
        "row": tile.first_row, "training": list(tile.training), "exact_first_year_v8_replay": replay,
        "fit_seconds": params_seconds, "seconds": time.monotonic() - start,
        "slow_independent_daily_replay": slow,
        "maximum_active_lead_days": {
            field: int(np.max(np.count_nonzero(gates[i][np.unique(selection)] > .1, axis=1)))
            for i, field in enumerate(FIELDS)
        },
    }
    write_json(receipt, record)
    return record


def evaluate(directory, config):
    case, rows = config["target"], config["tile_rows"]
    thermal, (rain, rain_name), truth = baseline_paths(case)
    old = xr.merge([tile_files(thermal, V8, rows)[list(THERMAL_COLUMNS)],
                    tile_files(rain, rain_name, rows)[list(RAIN)]], join="exact")
    observed = tile_files(truth, "truth", rows)
    model = tile_files(directory, MODE, rows)
    args = np.asarray(config["used_latitude_indices"]), np.asarray(config["longitude_indices"])
    result = {mode: sampled_score(observed, weather, *args)
              for mode, weather in (("v8", old), (MODE, model))}
    for mode, value in result.items():
        print(case, mode, skill_summary(value), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO))
    parser.add_argument("--out", required=True, type=type(HERE))
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--replay-rows", nargs="*", type=int, default=[])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--slow", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, config = matched_jobs(args.target, args.out.resolve(), rows=args.rows)
    for case in config["train"]:
        if not (INPUT / f"{case}-2015.npy").is_file():
            stage_source(case, INPUT)
    gates = fit_region_gate(tuple(config["train"]), INPUT)
    config.update(
        slow_independent_daily_replay=args.slow,
        gate_sha256=hashlib.sha256(gates.tobytes()).hexdigest(),
        modes=[MODE], used_latitude_indices=np.concatenate([job.core.latitude_slots for job in jobs]).tolist(),
        start_sources={case: hashlib.sha256((INPUT / f"{case}-2015.npy").read_bytes()).hexdigest()
                       for case in config["train"]},
        new_sources={name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                     for name in ("start_state.py", "run_initialized_region.py", "initial_baseline.py", "region_initialization.py")},
    )
    manifest = args.out / "configuration.json"
    if manifest.is_file() and read(manifest) != config:
        raise ValueError("Existing results used a different initial condition model")
    write_json(manifest, config)
    began = time.monotonic()
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(run_tile, job, gates, job.core.first_row in args.replay_rows, args.slow) for job in jobs]
        for count, item in enumerate(as_completed(pending), 1):
            print(f"{args.target} initial-state {count}/{len(jobs)} {item.result()}", flush=True)
    result = {} if args.target == TEST_SCENARIO else evaluate(args.out, config)
    write_json(args.out / "run.json", {"configuration": config, "scores": result,
                                      "elapsed_seconds": time.monotonic() - began})


if __name__ == "__main__":
    main()
