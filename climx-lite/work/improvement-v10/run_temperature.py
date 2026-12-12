"""Run V10 weather-loss calibration and score the official ClimX indices."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "improvement-v9"))
from reference_v9 import ADDITIONAL_HOLDOUT, matched_jobs
from run_v8 import (
    DIMENSIONS, THERMAL_COLUMNS, Months, calendar_layout, equivalent_annual_indices, historical_weather,
    history_for, indices_xclim, projected_calendar, read, safe_workers, write_indices, write_json,
)
from run_v7 import LITE, NATIVE_STAGE, TEST_SCENARIO, CLIMX_INDEX_COLUMNS, RAIN, files_to_dataset
from climx_analog import TRAIN_SCENARIOS, LAT, LON, rnNSE, skill_summary
from joint_temperature import MODES, TEMPERATURE, alter, fit_loss, fit_transform, forecast_summary, interpolate

V8 = "historical-pattern"
COLUMNS = tuple(name for name in THERMAL_COLUMNS if name != "GSL")
CODE = ("joint_temperature.py", "run_temperature.py")


def baseline_paths(target):
    if target == ADDITIONAL_HOLDOUT:
        thermal = WORK / "improvement-v9" / "reference-ssp585"
        rain = WORK / "improvement-v9" / "validation-ssp585", "v8"
        return thermal, rain, thermal
    thermal = WORK / "improvement-v8" / f"temperature-{target}"
    rain = WORK / "improvement-v7" / f"validation-{target}", "v7"
    truth = WORK / "improvement-v4" / f"native-{target}"
    return thermal, rain, truth


def tile_run(job, modes, replay, component_base):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    destinations = {name: tile.output / f"{stem}-{name}.nc" for name in modes}
    receipt = tile.output / f"{stem}-check.json"
    if receipt.is_file() and all(path.is_file() for path in destinations.values()):
        return read(receipt)
    began = time.monotonic()
    indices_xclim._PERCENTILE_CACHE.clear()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    history = history_for(tile)
    targets = {field: fit_loss(tile, history, field) for field in TEMPERATURE}
    generate = historical_weather(job, layout, months)
    batches = range(0, tile.options[0].members, tile.batch)
    member_count = tile.options[0].members
    sums = {}
    for first in batches:
        _, fields = next(generate(first, (V8,)))
        for field, target in targets.items():
            moment, jacobian = forecast_summary(target, fields[field])
            if field in sums:
                sums[field][0][...] += moment
                sums[field][1][...] += jacobian
            else:
                sums[field] = moment, jacobian
    fitted = {}
    for name in modes:
        fitted[name] = {}
        for field, loss in targets.items():
            observed, derivative = (value / member_count for value in sums[field])
            fitted[name][field] = interpolate(fit_transform(loss, observed, derivative, name))
    fit = time.monotonic() - began
    coordinate = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    names = (*modes, V8) if replay else modes
    totals = {}
    for first in batches:
        _, fields = next(generate(first, (V8,)))
        for name in names:
            modified = fields if name == V8 else {
                "tas": fields["tas"],
                **{field: alter(fields[field], targets[field], fitted[name][field], months, fields["tas"])
                   for field in TEMPERATURE},
            }
            if not all(np.isfinite(values).all() for values in modified.values()):
                raise ValueError(f"{name} generated non-finite weather")
            forecast = xr.Dataset({field: (DIMENSIONS, value) for field, value in modified.items()},
                                  coords=coordinate)
            annual = equivalent_annual_indices(forecast, history, group_years=tile.index_years, columns=COLUMNS)
            subtotal = annual.fillna(0).astype(np.float64).sum("realization")
            totals[name] = subtotal if name not in totals else totals[name] + subtotal
    for name, total in totals.items():
        result = (total / member_count).astype(np.float32)
        if name == V8:
            with xr.open_dataset(component_base) as expected:
                xr.testing.assert_equal(result[list(COLUMNS)], expected[list(COLUMNS)])
        else:
            write_indices(result, destinations[name])
    result = {
        "row": tile.first_row, "exact_v8_temperature_replay": replay,
        "training": list(tile.training), "fit_seconds": fit, "seconds": time.monotonic() - began,
        "mean_absolute_daily_parameters_kelvin": {
            mode: {field: np.abs(values).mean(axis=(0, 1, 2, 3)).tolist() for field, values in coefficients.items()}
            for mode, coefficients in fitted.items()
        },
    }
    write_json(receipt, result)
    return result


def sampled_score(truth, model, latitude, longitude):
    """Use the same per-cell and area-weighted AR6 aggregation as the pinned scorer."""
    truth, model = xr.align(truth, model, join="exact")
    region_mask, native_latitude = rnNSE._decode_mask()
    regions = region_mask[latitude[:, None], longitude].ravel()
    area = np.broadcast_to(np.cos(np.deg2rad(native_latitude[latitude]))[:, None],
                           (len(latitude), len(longitude))).ravel()
    masks = np.unique(regions[regions >= 0])
    scores = {}
    for name in CLIMX_INDEX_COLUMNS:
        observed = truth[name].transpose("time", "lat", "lon").fillna(0).values.reshape(len(truth.time), -1)
        expected = model[name].transpose("time", "lat", "lon").fillna(0).values.reshape(len(truth.time), -1)
        variance = np.var(observed.astype(np.float64), axis=0)
        mse = np.mean(np.square(expected.astype(np.float64) - observed), axis=0)
        active = (variance > rnNSE._VAR_EPS_SQ) & (regions >= 0)
        cell_score = (variance[active] - mse[active]) / (variance[active] + mse[active])
        sums = np.bincount(regions[active], weights=cell_score * area[active], minlength=max(masks)+1)
        weights = np.bincount(regions[active], weights=area[active], minlength=max(masks)+1)
        scores[name] = float(np.mean(sums[weights > 0] / weights[weights > 0])) if active.any() else 0.
    scores["nNSE"] = float(np.mean(list(scores.values())))
    return scores


def tile_files(folder, name, rows):
    buffers = []
    for row in rows:
        path = folder / f"tile-{row:03d}-{name}.nc"
        with xr.open_dataset(path) as source:
            buffers.append(source.load())
    return xr.concat(buffers, dim="lat")


def score(output, config, names):
    target = config["target"]
    rows = config["tile_rows"]
    thermal, (rain, rain_name), truth = baseline_paths(target)
    observed = tile_files(truth, "truth", rows)
    original = tile_files(thermal, V8, rows)
    v7_rain = tile_files(rain, rain_name, rows)[list(RAIN)]
    reference = xr.merge([original[list(THERMAL_COLUMNS)], v7_rain], join="exact")
    latitude = np.asarray(config["used_latitude_indices"])
    longitude = np.asarray(config["longitude_indices"])
    results = {"v8": sampled_score(observed, reference, latitude, longitude)}
    if target != ADDITIONAL_HOLDOUT:
        v7 = tile_files(rain, "v7", rows)
        results["v7"] = sampled_score(observed, v7, latitude, longitude)
    for mode in names:
        updated = tile_files(output, mode, rows)[list(COLUMNS)]
        ensemble = xr.merge([reference.drop_vars(list(COLUMNS)), updated], join="exact")
        results[mode] = sampled_score(observed, ensemble, latitude, longitude)
    for name, metrics in results.items():
        print(f"{target} {name}: {skill_summary(metrics)}", flush=True)
    return results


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
        raise ValueError("Existing output belongs to a different experiment")
    write_json(manifest, config)
    if args.target == TEST_SCENARIO:
        thermal = WORK / "improvement-v8" / "native-temperature"
    else:
        thermal, _, _ = baseline_paths(args.target)
    began = time.monotonic()
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(tile_run, job, tuple(args.modes), job.core.first_row in args.replay_rows,
                               thermal / f"tile-{job.core.first_row:03d}-{V8}.nc") for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            print(f"{args.target} thermal {count}/{len(jobs)} {future.result()}", flush=True)
    scores = {} if args.target == TEST_SCENARIO else score(output, config, args.modes)
    write_json(output / "run.json", {"configuration": config, "scores": scores,
                                     "elapsed_seconds": time.monotonic() - began})


if __name__ == "__main__":
    main()
