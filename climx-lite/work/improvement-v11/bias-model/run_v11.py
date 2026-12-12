"""Fit V11 weather calibration and produce matched or full-resolution forecasts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from regional_temperature import ANCHOR_DAYS, MODES, alter, calibrate, sample_forecast, targets
from weather_statistics import CACHE, HERE, HISTORY, RESEARCH, WORK
from seasonal_response import THERMAL, alter as asymmetric, fit as seasonal_fit
from run_temperature import (
    CLIMX_INDEX_COLUMNS, DIMENSIONS, Months, RAIN, TEST_SCENARIO, THERMAL_COLUMNS, TRAIN_SCENARIOS, V8,
    baseline_paths, calendar_layout, equivalent_annual_indices, historical_weather, history_for, indices_xclim,
    matched_jobs, projected_calendar, read, safe_workers, sampled_score, skill_summary, tile_files, write_indices,
    write_json,
)
from prepare_v7 import region_grid
from temperature_check import MonthBlend

V10 = "initialized-region"
CODE = (*(HERE / name for name in ("weather_statistics.py", "regional_temperature.py", "run_v11.py")),
        RESEARCH / "seasonal_response.py")


def reference_dir(case):
    if case == TEST_SCENARIO:
        return WORK / "improvement-v10" / "native-initialization"
    return WORK / "improvement-v10" / f"region-confirm-{case}"


def checked_inputs(target, output, rows):
    reference = reference_dir(target)
    jobs, config = matched_jobs(target, output, rows=rows)
    control = read(reference / "run.json")["configuration"]
    comparable = ("target", "train", "fitted_gmst_from", "donor_sources", "members", "batch", "index_years",
                  "latitude_indices", "longitude_indices", "daily_projection", "release")
    if any(config[key] != control[key] for key in comparable):
        raise ValueError("The model is not paired with the matching V10 ensemble and data split")
    config["control_run_sha256"] = hashlib.sha256((reference / "run.json").read_bytes()).hexdigest()
    config["calibration_sources"] = {
        case: read(CACHE / case / "source.json") for case in (*config["train"], HISTORY)
    }
    if target in config["calibration_sources"]:
        raise ValueError("Held-out weather cannot enter calibration")
    config["sources"] = {str(path.relative_to(WORK)): hashlib.sha256(path.read_bytes()).hexdigest() for path in CODE}
    return jobs, config


def fitted_model(job, generate, layout, members, seasonal):
    tile = job.core
    zones = region_grid()[0][tile.latitude_slots[:, None], tile.longitude_slots]
    expected = targets(tile, zones)
    dates = tuple(column[ANCHOR_DAYS] for column in layout)
    moments = np.zeros(expected.mean.shape, dtype=np.float64)
    derivative = np.zeros((*expected.mean.shape, 3), dtype=np.float64)
    for first in range(0, members, tile.batch):
        _, fields = next(generate(first, (V8,)))
        selected = {key: value[:, ANCHOR_DAYS].copy() for key, value in fields.items()}
        weather = asymmetric(selected, seasonal, tile, dates, first, True)
        values, response = sample_forecast(weather["tasmin"], expected)
        moments += values
        derivative += response
    return calibrate(expected, moments / members, derivative / members)


def run_tile(job, modes, replay):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    paths = {mode: tile.output / f"{stem}-{mode}.nc" for mode in modes}
    receipt = tile.output / f"{stem}-check.json"
    if receipt.is_file() and all(path.is_file() for path in paths.values()):
        return read(receipt)
    began = time.monotonic()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)
    generate = historical_weather(job, layout, months)
    seasonal = {field: seasonal_fit(tile, field, field != "tas") for field in THERMAL}
    members = tile.options[0].members
    correction = fitted_model(job, generate, layout, members, seasonal)
    fit_seconds = time.monotonic() - began
    coordinates = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    totals = {}
    names = (*modes, V8) if replay else modes
    for first in range(0, members, tile.batch):
        _, raw = next(generate(first, (V8,)))
        enhanced = asymmetric(raw, seasonal, tile, layout, first, True)
        for mode in names:
            weather = raw if mode == V8 else alter(enhanced, correction, blend, mode)
            if not all(np.isfinite(values).all() for values in weather.values()):
                raise ValueError(f"Non-finite daily weather for {mode}")
            labeled = xr.Dataset({key: (DIMENSIONS, value) for key, value in weather.items()}, coords=coordinates)
            annual = equivalent_annual_indices(labeled, history, group_years=tile.index_years, columns=THERMAL_COLUMNS)
            value = annual.fillna(0).astype(np.float64).sum("realization")
            totals[mode] = value if first == 0 else totals[mode] + value
    if replay:
        old = (WORK / "improvement-v8" / "native-temperature") if tile.target == TEST_SCENARIO else baseline_paths(tile.target)[0]
        with xr.open_dataset(old / f"{stem}-{V8}.nc") as archived:
            reproduced = (totals.pop(V8) / members).astype(np.float32)
            xr.testing.assert_equal(archived[list(THERMAL_COLUMNS)], reproduced[list(THERMAL_COLUMNS)])
    with xr.open_dataset(reference_dir(tile.target) / f"{stem}-{V10}.nc") as v10:
        # V11 uses the same initialization in 2015 and the same precipitation emulator.
        # Use their already-computed annual outputs and calculate every changed index from V11 daily temperatures.
        for mode, values in totals.items():
            forecast = (values / members).astype(np.float32)[list(THERMAL_COLUMNS)]
            temperature = xr.concat([v10[list(THERMAL_COLUMNS)].isel(time=[0]), forecast.isel(time=slice(1, None))],
                                    dim="time")
            full = xr.merge([temperature, v10[list(RAIN)]], join="exact")[list(CLIMX_INDEX_COLUMNS)]
            write_indices(full.transpose("time", "lat", "lon"), paths[mode])
    flat = correction.adjustments.reshape(-1, 12, *correction.adjustments.shape[1:])
    item = {
        "row": tile.first_row, "training": list(tile.training), "exact_v8_temperature_replay": replay,
        "mean_absolute_bias_coefficients_kelvin": np.abs(flat).mean(axis=(0, 1, 2, 3)).tolist(),
        "max_absolute_bias_coefficients_kelvin": np.abs(flat).max(axis=(0, 1, 2, 3)).tolist(),
        "fit_seconds": fit_seconds, "seconds": time.monotonic() - began,
    }
    write_json(receipt, item)
    return item


def evaluate(output, configuration, modes):
    case, rows = configuration["target"], configuration["tile_rows"]
    baseline = tile_files(reference_dir(case), V10, rows)
    truth = tile_files(baseline_paths(case)[-1], "truth", rows)
    geometry = np.asarray(configuration["used_latitude_indices"]), np.asarray(configuration["longitude_indices"])
    results = {"v10": sampled_score(truth, baseline, *geometry)}
    for mode in modes:
        forecast = tile_files(output, mode, rows)
        xr.testing.assert_equal(forecast[list(RAIN)], baseline[list(RAIN)])
        xr.testing.assert_equal(forecast.isel(time=[0]), baseline.isel(time=[0]))
        results[mode] = sampled_score(truth, forecast, *geometry)
    for key, result in results.items():
        print(case, key, skill_summary(result), {index: result[index] for index in ("TR", "FD", "TNn")}, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", default=3, type=int)
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--replay-rows", nargs="*", type=int, default=[])
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out.resolve()
    jobs, config = checked_inputs(args.target, output, args.rows)
    config.update(modes=args.modes,
                  used_latitude_indices=np.concatenate([job.core.latitude_slots for job in jobs]).tolist())
    manifest = output / "configuration.json"
    if manifest.is_file() and read(manifest) != config:
        raise ValueError("An incompatible forecast already occupies the output directory")
    write_json(manifest, config)
    began = time.monotonic()
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(run_tile, job, tuple(args.modes), job.core.first_row in args.replay_rows)
                   for job in jobs]
        for count, task in enumerate(as_completed(pending), 1):
            item = task.result()
            if len(jobs) < 10 or count % 4 == 0 or count in (1, len(jobs)) or item["exact_v8_temperature_replay"]:
                print(f"{args.target} {count}/{len(jobs)} {item}", flush=True)
    scores = {} if args.target == TEST_SCENARIO else evaluate(output, config, args.modes)
    write_json(output / "run.json", {"configuration": config, "scores": scores,
                                     "elapsed_seconds": time.monotonic() - began})


if __name__ == "__main__":
    main()
