"""Apply a nonlinear warming response to the V14 daily temperatures and rescore."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from rain_donors import HERE
from curve_adjustments import cache, from_cache
from run_rain_reservoir import CURRENT, LABEL, PAIRED, latest
from run_threshold_weather import (
    ANCHOR_DAYS, CLIMX_INDEX_COLUMNS, DIMENSIONS, PERIODS, TRAIN_SCENARIOS, bank,
    baseline_paths, calendar_layout, digest, equivalent_annual_indices, geography, history_for,
    indices_xclim, matching, Months, projected_calendar, read, record, region_grid, safe_workers,
    sampled_score, tile_files, write_indices,
)
from run_temperature import RAIN, THERMAL_COLUMNS
from temperature_check import MonthBlend
from threshold_weather import CENTERED, CONSENSUS, alter, learn, observe, solve

FIELDS = ("tas", "tasmin", "tasmax")
CURVED = "seasonal-warming-curve"
SHRUNK = "shrunk-seasonal-warming-curve"
BIAS_ONLY = "seasonal-bias-only"
MODES = (CURVED, SHRUNK, BIAS_ONLY)
STRENGTH = {CURVED: .82, SHRUNK: .45, BIAS_ONLY: .82}
METHODS = {"tasmin": CENTERED, "tasmax": CONSENSUS}
SOURCES = ("curve_adjustments.py", "screen_thermal_curve.py", "run_daily_curve.py")


def v14_temperature(job, months, layout, blend):
    tile = job.core
    grid = region_grid()[0][tile.latitude_slots[:, None], tile.longitude_slots]
    members = tile.options[0].members
    make, fitted = {}, {}
    for field, method in METHODS.items():
        goal = learn(tile, grid, field)
        generate = bank(job, field, layout, months, blend, fast_daylight=field == "tasmax")
        totals = None
        for first in range(0, members, tile.batch):
            raw, _ = generate(first, ANCHOR_DAYS)
            values = observe(raw, field)
            totals = values if totals is None else totals + values
        make[field] = generate
        fitted[field] = solve(tile, goal, totals / members, (method,))[method]

    def prediction(first, dates):
        original = {}
        for field in METHODS:
            values, mean = make[field](first, dates)
            original[field] = alter(values, mean, fitted[field], blend, dates, field)
            original["tas"] = mean
        return original

    return prediction


def drift_daily(values, offsets, blend, dates, strength):
    result = {field: np.empty_like(values[field]) for field in FIELDS}
    for first in range(0, len(dates), 1460):
        span = slice(first, first + 1460)
        selected = dates[span]
        for field in FIELDS:
            result[field][:, span] = values[field][:, span] + strength * blend.apply(offsets[field], selected)
    np.minimum(result["tasmin"], result["tas"], out=result["tasmin"])
    np.maximum(result["tasmax"], result["tas"], out=result["tasmax"])
    return result


def stationary_offsets(offsets):
    result = {}
    for field, values in offsets.items():
        shape = (86, 12, *values.shape[1:])
        monthly = values.reshape(shape)[1:-1].mean(axis=0, dtype=np.float64).astype(np.float32)
        result[field] = np.broadcast_to(monthly, shape).reshape(values.shape)
    return result


def tile_run(job, offset_file, modes, years, replay):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    stamp = tile.output / f"{stem}-check.json"
    paths = {mode: tile.output / f"{stem}-{mode}.nc" for mode in modes}
    if stamp.is_file() and all(path.is_file() for path in paths.values()):
        return read(stamp)
    began = time.monotonic()
    forecast_calendar = projected_calendar()
    layout = calendar_layout(forecast_calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    adjusted = from_cache(tile, offset_file)
    updates = {method: stationary_offsets(adjusted) if method == BIAS_ONLY else adjusted for method in modes}
    generate = v14_temperature(job, months, layout, blend)
    fitted = time.monotonic() - began
    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)[["tasmin", "tasmax"]]
    dates = np.arange(365, len(forecast_calendar))
    coordinates = {"time": forecast_calendar.values[dates], "lat": tile.latitude, "lon": tile.longitude}
    totals = {}

    def measure(name, output):
        ds = xr.Dataset({field: (DIMENSIONS, value) for field, value in output.items()}, coords=coordinates)
        years_out = equivalent_annual_indices(ds, history, group_years=years, columns=THERMAL_COLUMNS)
        summary = years_out.fillna(0).astype(np.float64).sum("realization")
        totals[name] = totals[name] + summary if name in totals else summary

    members = tile.options[0].members
    for first in range(0, members, tile.batch):
        prior = generate(first, dates)
        if replay:
            measure(CURRENT, prior)
        for method in modes:
            altered = drift_daily(prior, updates[method], blend, dates, STRENGTH[method])
            if not all(np.isfinite(arr).all() for arr in altered.values()):
                raise ValueError(f"Invalid daily temperatures in {method} {tile.target} {tile.first_row}")
            measure(method, altered)
    old = latest(tile.target, [tile.first_row])[list(THERMAL_COLUMNS)]
    if replay:
        replayed = (totals.pop(CURRENT) / members).astype(np.float32).transpose("time", "lat", "lon")
        xr.testing.assert_equal(replayed, old.isel(time=slice(1, None)))
    for name, path in paths.items():
        estimate = (totals[name] / members).astype(np.float32)
        output = xr.concat([old.isel(time=[0]), estimate], dim="time").transpose("time", "lat", "lon")
        write_indices(output[list(THERMAL_COLUMNS)], path)
    entry = {"scenario": tile.target, "row": tile.first_row, "members": members, "exact_v14_replay": replay,
             "fit_seconds": fitted, "elapsed_seconds": time.monotonic() - began,
             "mean_absolute_climate_offsets_K": {
                 method: {field: STRENGTH[method] * float(np.mean(abs(a))) for field, a in change.items()}
                 for method, change in updates.items()
             }}
    record(stamp, entry)
    return entry


def evaluate(case, config, directory, modes, partial):
    rows = config["tile_rows"]
    lat, lon, area, _, regional = geography(config)
    previous = latest(case, rows)
    truth = tile_files(baseline_paths(case)[-1], "truth", rows)
    forecasts = {CURRENT: previous}
    for mode in modes:
        revised = tile_files(directory, mode, rows)
        xr.testing.assert_equal(revised.isel(time=[0]), previous[list(THERMAL_COLUMNS)].isel(time=[0]))
        forecasts[mode] = xr.merge([revised, previous[list(RAIN)]], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    results = {}
    reference = read(PAIRED / "official-score-replay.json")["folds"][case]
    for start, stop in PERIODS:
        period = f"{start}-{stop}"
        date = slice(f"{start}-01-01", f"{stop}-01-01")
        result = {name: sampled_score(truth.sel(time=date), value.sel(time=date), lat, lon)
                  for name, value in forecasts.items()}
        if not partial:
            if int(area.sum()) != 1746 or regional != 46:
                raise ValueError(f"Incomplete V14 scoring geometry for {case}")
            expected = reference[period][LABEL]
            np.testing.assert_allclose([result[CURRENT][code] for code in expected], list(expected.values()), rtol=0., atol=1.e-8)
        results[period] = result
        print(case, period, {method: {key: round(scores[key] - result[CURRENT][key], 8)
                                     for key in (*THERMAL_COLUMNS, "nNSE")} for method, scores in result.items()},
              flush=True)
    return {"scores": results, "land_cells": int(area.sum()), "regions": regional}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--index-years", type=int, default=85)
    p.add_argument("--rows", type=int, nargs="+")
    p.add_argument("--replay-rows", type=int, nargs="*", default=[])
    p.add_argument("--reuse-curve-dir", type=Path)
    p.add_argument("--modes", choices=MODES, nargs="+", default=(CURVED,))
    args = p.parse_args()
    if args.workers < 1 or args.index_years < 1 or len(set(args.modes)) != len(args.modes):
        p.error("Expected distinct methods and positive worker and year counts")
    outputs, configs, tasks, curves = {}, {}, {}, {}
    previous = read(PAIRED / "run.json")["configuration"]
    for case in TRAIN_SCENARIOS:
        out = (args.out / case).resolve()
        out.mkdir(parents=True, exist_ok=True)
        jobs, cfg = matching(case, out, args.rows, (), args.index_years, args.replay_rows)
        fields = ("train", "release", "donor_sources", "latitude_indices", "longitude_indices", "model_sources", "members")
        if any(cfg[key] != previous[case][key] for key in fields):
            raise ValueError(f"{case} differs from the pinned V14 experiment")
        inputs = {name: previous[case][name] for name in ("threshold_sources", "threshold_archives")}
        cfg.update(inputs, nonlinear_methods=list(args.modes),
                   curved_temperature_sources={name: digest(HERE / name) for name in SOURCES})
        stamp = out / "configuration.json"
        existing_curve = out / f"{case}-monthly-curvature.npz"
        if args.reuse_curve_dir:
            from_prior = args.reuse_curve_dir / case
            curve = from_prior / existing_curve.name
            prior = read(from_prior / "configuration.json")
            verify = (*fields, "threshold_archives", "threshold_sources")
            if any(prior[key] != cfg[key] for key in verify) or digest(curve) != prior["monthly_curve_sha256"]:
                raise ValueError(f"{case} has mismatched existing temperature curvature")
            for key in ("curve_adjustments.py", "screen_thermal_curve.py"):
                if cfg["curved_temperature_sources"][key] != prior["curved_temperature_sources"][key]:
                    raise ValueError("The existing fit uses a different climate-response model")
        elif stamp.is_file() and existing_curve.is_file():
            curve = existing_curve
        else:
            curve = cache(jobs[0].core, out)
        cfg["monthly_curve_sha256"] = digest(curve)
        if stamp.is_file() and read(stamp) != cfg:
            raise ValueError(f"{case} output already has an incompatible forecast")
        record(stamp, cfg)
        curves[case], outputs[case], configs[case], tasks[case] = curve, out, cfg, jobs
    work = [job for block in zip(*tasks.values(), strict=True) for job in block]
    started = time.monotonic()
    workers = safe_workers(args.workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(tile_run, job, curves[job.core.target], args.modes, args.index_years,
                               job.core.first_row in args.replay_rows) for job in work]
        for count, result in enumerate(as_completed(pending), 1):
            print(f"{count}/{len(work)}", result.result(), flush=True)
    folds = {case: evaluate(case, configs[case], outputs[case], args.modes, args.rows is not None)
             for case in TRAIN_SCENARIOS}
    record(args.out / "run.json", {"folds": folds, "configuration": configs, "elapsed_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
