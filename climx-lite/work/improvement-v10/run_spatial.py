"""Evaluate spatially regularized monthly climate responses through daily weather."""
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
    DIMENSIONS, HERE, Months, TEST_SCENARIO, THERMAL_COLUMNS, TRAIN_SCENARIOS, V8, baseline_paths,
    calendar_layout, equivalent_annual_indices, historical_weather, history_for, indices_xclim, matched_jobs,
    projected_calendar, read, safe_workers, score, write_indices, write_json,
)
from temperature_check import MonthBlend
from spatial_response import FIELDS, MODES, fit_response


def replay_tile(job, modes):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    paths = {mode: tile.output / f"{stem}-{mode}.nc" for mode in modes}
    receipt = tile.output / f"{stem}-check.json"
    if receipt.is_file() and all(path.is_file() for path in paths.values()):
        return read(receipt)
    began = time.monotonic()
    indices_xclim._PERCENTILE_CACHE.clear()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    history = history_for(tile)
    coefficients = {field: fit_response(tile, field)[0] for field in FIELDS}
    blend = MonthBlend.create(months)
    generate = historical_weather(job, layout, months)
    shape = len(tile.latitude), len(tile.longitude)
    daily_response = {mode: {field: coefficients[field][mode].reshape(-1, *shape) for field in FIELDS}
                      for mode in modes}
    seconds_fit = time.monotonic() - began
    coords = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    count = tile.options[0].members
    forecasts = {}
    for first in range(0, count, tile.batch):
        _, raw = next(generate(first, (V8,)))
        for mode in modes:
            fields = {field: np.empty_like(raw[field]) for field in FIELDS}
            for start in range(0, len(calendar), 730):
                dates = slice(start, start + 730)
                for field in FIELDS:
                    fields[field][:, dates] = raw[field][:, dates] + blend.apply(daily_response[mode][field], dates)
            np.minimum(fields["tasmin"], fields["tas"], out=fields["tasmin"])
            np.maximum(fields["tasmax"], fields["tas"], out=fields["tasmax"])
            if not all(np.isfinite(value).all() for value in fields.values()):
                raise ValueError("Spatial climate response produced non-finite daily weather")
            daily = xr.Dataset({field: (DIMENSIONS, value) for field, value in fields.items()}, coords=coords)
            indices = equivalent_annual_indices(daily, history, group_years=tile.index_years, columns=THERMAL_COLUMNS)
            accumulated = indices.fillna(0).astype(np.float64).sum("realization")
            forecasts[mode] = accumulated if mode not in forecasts else forecasts[mode] + accumulated
    for mode, total in forecasts.items():
        write_indices((total / count).astype(np.float32), paths[mode])
    item = {"row": tile.first_row, "seconds": time.monotonic() - began, "fit_seconds": seconds_fit,
            "training": list(tile.training),
            "mean_absolute_monthly_adjustment_kelvin": {
                mode: {field: float(np.abs(value).mean()) for field, value in weather.items()}
                for mode, weather in daily_response.items()
            }}
    write_json(receipt, item)
    return item


def evaluate(output, config, names):
    from run_temperature import RAIN, sampled_score, skill_summary, tile_files
    target, rows = config["target"], config["tile_rows"]
    baseline, (rain, rain_name), truth = baseline_paths(target)
    rain = tile_files(rain, rain_name, rows)[list(RAIN)]
    observed = tile_files(truth, "truth", rows)
    latitude = np.asarray(config["used_latitude_indices"])
    longitude = np.asarray(config["longitude_indices"])
    sources = {"v8": (baseline, V8), **{name: (output, name) for name in names}}
    results = {}
    for name, (directory, member) in sources.items():
        thermal = tile_files(directory, member, rows)[list(THERMAL_COLUMNS)]
        results[name] = sampled_score(observed, xr.merge([thermal, rain], join="exact"), latitude, longitude)
        print(target, name, skill_summary(results[name]), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO))
    parser.add_argument("--modes", choices=MODES, nargs="+", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out.resolve()
    jobs, config = matched_jobs(args.target, output, rows=args.rows)
    config.update(
        modes=args.modes, used_latitude_indices=np.concatenate([job.core.latitude_slots for job in jobs]).tolist(),
        new_sources={name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                     for name in ("spatial_response.py", "run_spatial.py")},
    )
    manifest = output / "configuration.json"
    if manifest.is_file() and read(manifest) != config:
        raise ValueError("Existing result belongs to a different spatial response model")
    write_json(manifest, config)
    began = time.monotonic()
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(replay_tile, job, tuple(args.modes)) for job in jobs]
        for number, future in enumerate(as_completed(pending), 1):
            print(f"{args.target} spatial {number}/{len(jobs)} {future.result()}", flush=True)
    result = {} if args.target == TEST_SCENARIO else evaluate(output, config, args.modes)
    write_json(output / "run.json", {"configuration": config, "scores": result,
                                    "elapsed_seconds": time.monotonic() - began})


if __name__ == "__main__":
    main()
