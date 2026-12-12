"""Run matched V15 holdouts and original-resolution ClimX weather projections."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from seasonal_bias_native import HERE, NORMAL, SOURCE, cached_bias, full_months
from day_thresholds_v15 import HOT, MODES, choose_maximum, low_warming_weight, refit, v14_bank
from run_rain_reservoir import CURRENT, PAIRED, latest
from run_threshold_weather import (
    CLIMX_INDEX_COLUMNS, COLUMNS, DIMENSIONS, PERIODS, TEST_SCENARIO, TRAIN_SCENARIOS, Months,
    baseline_paths, calendar_layout, digest, equivalent_annual_indices, geography, history_for, indices_xclim,
    matching, native_regions, projected_calendar, read, record, region_fingerprint, safe_workers, tile_files,
    write_indices,
)
from run_temperature import sampled_score
from temperature_check import MonthBlend

LOWER, UPPER = "lower", "upper"
STATIONARY = "seasonal-bias-only"
BRANCHES = {LOWER: (*COLUMNS["tasmin"], "GSL"), UPPER: COLUMNS["tasmax"]}
ARCHIVED = HERE / "curve-bias-validation"
SOURCE_FILES = ("day_thresholds_v15.py", "seasonal_bias_native.py", "run_v15.py")


def existing_bias(case, rows):
    return tile_files(ARCHIVED / case, STATIONARY, rows)


def forecast_setup(case, path, args):
    jobs, settings = matching(case, path, args.rows, (), args.index_years, args.replay_rows)
    validation = case != TEST_SCENARIO
    if validation:
        bias = SOURCE / case / f"{case}-monthly-curvature.npz"
        prior = read(SOURCE / case / "configuration.json")
        paired = ("train", "release", "model_sources", "members", "latitude_indices", "longitude_indices")
        if any(prior[key] != settings[key] for key in paired) or digest(bias) != prior["monthly_curve_sha256"]:
            raise ValueError(f"{case} differs from the archived stationary-bias holdout")
        bias_receipt = {"sha256": prior["monthly_curve_sha256"], "scenario": case, "training": settings["train"]}
    else:
        bias_receipt = read(args.bias_dir / f"{case}-seasonal-bias.json")
        bias = args.bias_dir / bias_receipt["filename"]
        if (bias_receipt["training"] != settings["train"] or bias_receipt["release"] != settings["release"]
                or bias_receipt["scenario"] != case or digest(bias) != bias_receipt["sha256"]):
            raise ValueError("The native seasonal correction does not match the SSP2-4.5 inputs")
    active = jobs[0].core
    weight = low_warming_weight(active)
    settings.update(
        v15_section=args.section,
        v15_methods=list(args.modes),
        weak_warming_weight=weight,
        stationary_bias=bias_receipt,
        v15_sources={name: digest(HERE / name) for name in SOURCE_FILES},
        archived_v14_score_sha256=digest(PAIRED / "official-score-replay.json"),
        spatial_support=region_fingerprint() if not validation else None,
        fast_daylight=not args.reference_daylight,
    )
    if validation and not weight:
        proof = next((job for job in jobs if job.core.first_row == 18), jobs[0])
        settings["zero_weight_replay_row"] = proof.core.first_row
    manifest = path / "configuration.json"
    if manifest.is_file() and read(manifest) != settings:
        raise ValueError(f"{path} already contains output from a different run")
    record(manifest, settings)
    return jobs, settings, bias


def area_subset(job):
    tile = job.core
    shape = len(tile.latitude), len(tile.longitude)
    if tile.validation:
        return job, np.ones(shape, dtype=bool), np.ones(shape[-1], dtype=bool)
    area = native_regions()[tile.latitude_slots[:, None], tile.longitude_slots]
    active = area.any(axis=0)
    subset = replace(tile, longitude_slots=tile.longitude_slots[active], longitude=tile.longitude[active])
    return replace(job, core=subset), area, active


def stitched(before, forecast, area, active):
    if active.all() and area.all():
        return forecast
    result = before.copy(deep=True)
    for code in forecast:
        applied = result[code].values
        applied[:, :, active] = np.where(area[:, active], forecast[code].values, applied[:, :, active])
    return result


def tile_projection(job, section, modes, bias, years, replay, weight, fast):
    original = job.core
    stem = f"tile-{original.first_row:03d}"
    written = {name: original.output / f"{stem}-{section}-{name}.nc" for name in modes}
    receipt = original.output / f"{stem}-{section}-check.json"
    if receipt.is_file() and all(path.is_file() for path in written.values()):
        return read(receipt)
    began = time.monotonic()
    columns = list(BRANCHES[section])
    complete = latest(original.target, [original.first_row])[columns]
    job, area, active = area_subset(job)
    tile = job.core
    members = tile.options[0].members
    item = {"scenario": tile.target, "tile_row": tile.first_row, "training": list(tile.training),
            "members": members, "section": section, "methods": list(modes), "selected_grid_cells": int(area.sum()),
            "weights_from_forcing_only": weight, "exact_v14_replay": False, "exact_stationary_replay": False}
    if not active.any():
        for target in written.values():
            write_indices(complete, target)
        item["elapsed_seconds"] = time.monotonic() - began
        record(receipt, item)
        return item
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    field = "tasmin" if section == LOWER else HOT
    generator = v14_bank(job, field, layout, months, blend, fast=fast)
    trained = refit(tile, generator, modes, members) if section == UPPER and weight else {}
    item["fit_seconds"] = time.monotonic() - began
    indices_xclim._PERCENTILE_CACHE.clear()
    historic = history_for(tile)[[field]]
    lookup = np.arange(365, len(calendar))
    coordinates = {"time": calendar.values[lookup], "lat": tile.latitude, "lon": tile.longitude}
    earlier = complete.isel(lon=np.flatnonzero(active))
    coefficients = {key: full_months(value) for key, value in cached_bias(tile, bias).items()}
    time_offsets = {key: NORMAL * blend.apply(coefficients[key], lookup) for key in (field, "tas")}
    totals = {}

    def measure(name, maximum, mean):
        data = {field: (DIMENSIONS, maximum)}
        if section == LOWER:
            data["tas"] = (DIMENSIONS, mean)
        completed = equivalent_annual_indices(xr.Dataset(data, coords=coordinates), historic,
                                             group_years=years, columns=columns)
        total = completed.fillna(0).astype(np.float64).sum("realization")
        totals[name] = totals[name] + total if name in totals else total

    for first in range(0, members, tile.batch):
        source, mean = generator.generate(first, lookup)
        if replay:
            measure(CURRENT, source, mean)
        average = mean + time_offsets["tas"]
        delta = time_offsets[field]
        default = np.minimum(source + delta, average) if section == LOWER else None
        if section == UPPER and not weight:
            default = np.maximum(source + delta, average)
        for mode in modes:
            result = default if default is not None else choose_maximum(
                source, average, delta, trained[mode], blend, lookup, weight, mode,
            )
            invalid = result > average if section == LOWER else result < average
            if invalid.any() or not np.isfinite(result).all():
                raise ValueError(f"Unphysical daily weather for {tile.target} at row {tile.first_row}")
            measure(mode, result, average)

    def finish(name):
        ordered = (totals[name] / members).astype(np.float32).transpose("time", "lat", "lon")
        return xr.concat([earlier.isel(time=[0]), ordered], dim="time")[columns]

    if replay:
        original_v14 = finish(CURRENT)
        xr.testing.assert_equal(stitched(complete, original_v14, area, active), complete)
        item["exact_v14_replay"] = True
    unchanged_path = existing_bias(tile.target, [tile.first_row])[columns] if tile.validation and not weight else None
    for name, path in written.items():
        prediction = stitched(complete, finish(name), area, active)
        if unchanged_path is not None:
            xr.testing.assert_equal(prediction, unchanged_path)
            item["exact_stationary_replay"] = True
        write_indices(prediction, path)
    item["elapsed_seconds"] = time.monotonic() - began
    record(receipt, item)
    return item


def validation_predictions(case, config, out, modes):
    rows = config["tile_rows"]
    original = latest(case, rows)
    stationary = existing_bias(case, rows)
    untouched = xr.merge([original.drop_vars(list(stationary.data_vars)), stationary], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    forecasts = {CURRENT: original, STATIONARY: untouched}
    if not config["weak_warming_weight"]:
        row = config["zero_weight_replay_row"]
        replay = read(out / f"tile-{row:03d}-upper-check.json")
        if not replay["exact_stationary_replay"] or not replay["exact_v14_replay"]:
            raise ValueError(f"{case} needs an independent replay of the stationary-bias prediction")
        forecasts.update({name: untouched for name in modes})
    else:
        for name in modes:
            changed = tile_files(out, f"upper-{name}", rows)
            xr.testing.assert_equal(changed.isel(time=[0]), original[list(BRANCHES[UPPER])].isel(time=[0]))
            forecasts[name] = xr.merge([untouched.drop_vars(list(BRANCHES[UPPER])), changed],
                                       join="exact")[list(CLIMX_INDEX_COLUMNS)]
    return forecasts


def comparison(case, config, out, modes, partial):
    rows = config["tile_rows"]
    latitude, longitude, mask, _, regions = geography(config)
    real = tile_files(baseline_paths(case)[-1], "truth", rows)
    forecasts = validation_predictions(case, config, out, modes)
    prior = read(HERE / "official-comparison.json")["folds"][case]
    result = {}
    for first, last in PERIODS:
        period = f"{first}-{last}"
        dates = slice(f"{first}-01-01", f"{last}-01-01")
        truth = real.sel(time=dates)
        scores = {name: sampled_score(truth, values.sel(time=dates), latitude, longitude)
                  for name, values in forecasts.items()}
        if not partial:
            if mask.sum() != 1746 or regions != 46:
                raise ValueError(f"{case} did not use the pinned V14 evaluation grid")
            for name in (CURRENT, STATIONARY):
                wanted = prior[period][name]
                np.testing.assert_allclose([scores[name][code] for code in wanted],
                                           list(wanted.values()), atol=1.e-8, rtol=0.)
        result[period] = scores
        print(case, period, {mode: {k: round(s[k] - scores[CURRENT][k], 8) for k in ("nNSE", "SU", "ID", "TXx", "WSDI")}
                            for mode, s in scores.items()}, flush=True)
    return {"scores": result, "land_cells": int(mask.sum()), "regions": regions}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("validate", TEST_SCENARIO, *TRAIN_SCENARIOS))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--section", choices=(UPPER, LOWER), default=UPPER)
    p.add_argument("--rows", type=int, nargs="+")
    p.add_argument("--replay-rows", type=int, nargs="*", default=[])
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--index-years", type=int, default=85)
    p.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--bias-dir", type=Path, default=HERE / "native-seasonal-bias")
    p.add_argument("--reference-daylight", action="store_true")
    args = p.parse_args()
    if args.section == LOWER:
        if args.case != TEST_SCENARIO:
            p.error("Validation reuses the independent daily nighttime and growing-season calculation")
        args.modes = (STATIONARY,)
    if args.workers < 1 or args.index_years < 1 or len(args.modes) != len(set(args.modes)):
        p.error("Use positive workers and index periods and distinct modes")
    validation = args.case == "validate"
    cases = TRAIN_SCENARIOS if validation else (args.case,)
    setup, dirs, work = {}, {}, []
    for case in cases:
        out = (args.out / case if validation else args.out).resolve()
        out.mkdir(exist_ok=True, parents=True)
        jobs, cfg, bias = forecast_setup(case, out, args)
        weight = cfg["weak_warming_weight"]
        if case != TEST_SCENARIO and not weight:
            proof = next(job for job in jobs if job.core.first_row == cfg["zero_weight_replay_row"])
            work.append((proof, args.section, tuple(args.modes[:1]), bias, args.index_years, True, weight,
                         not args.reference_daylight))
        else:
            for job in jobs:
                replay = job.core.first_row in args.replay_rows
                work.append((job, args.section, tuple(args.modes), bias, args.index_years, replay, weight,
                             not args.reference_daylight))
        setup[case], dirs[case] = cfg, out
    start = time.monotonic()
    workers = safe_workers(args.workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        active = [pool.submit(tile_projection, *job) for job in work]
        for count, result in enumerate(as_completed(active), 1):
            print(f"{count}/{len(work)}", result.result(), flush=True)
    measured = {case: comparison(case, setup[case], dirs[case], args.modes, args.rows is not None)
                for case in cases if case != TEST_SCENARIO}
    record(args.out / "run.json", {"configuration": setup, "folds": measured, "workers": workers,
                                  "elapsed_seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
