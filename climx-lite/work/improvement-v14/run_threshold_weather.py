"""Validate the calibration of fixed temperature thresholds on daily ClimX forecasts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
from itertools import product
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from threshold_archive import CACHE, FIELDS, HERE
from threshold_weather import MODES, alter, learn, observe, solve
from run_regimes import (
    CONTROL, DIMENSIONS, PERIODS, V13, V13_MODEL, CLIMX_INDEX_COLUMNS, TEST_SCENARIO, TRAIN_SCENARIOS,
    baseline_paths, calendar_layout, digest, equivalent_annual_indices, fit_v13, geography, history_for,
    indices_xclim, matching, Months, previous_nights, projected_calendar, read, record, reference, region_grid,
    safe_workers, sampled_score, tile_files, write_indices,
)
from run_temperature import rnNSE
from run_v8 import historical_weather
from seasonal_response import THERMAL, alter as response_weather, fit as fit_season
from regional_temperature import ANCHOR_DAYS
from temperature_check import MonthBlend
from weather_statistics import HISTORY

COLUMNS = {"tasmin": ("FD", "TR", "TNn", "CSDI"), "tasmax": ("TXx", "SU", "ID", "WSDI")}
SOURCES = ("threshold_archive.py", "threshold_weather.py", "run_threshold_weather.py")


def native_regions():
    return rnNSE._decode_mask()[0] >= 0


def region_fingerprint():
    mask = native_regions()
    return {"active_cells": int(mask.sum()), "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest()}


def bank(job, field, layout, months, blend, fast_daylight=False):
    if field == "tasmin":
        generate, fitted, pivot, _ = fit_v13(job, layout, months, blend, (V13_MODEL,))

        def minimum(first, dates):
            weather = generate(first, dates)
            return previous_nights(weather, fitted[V13_MODEL], pivot, blend, dates), weather["tas"]

        return minimum

    if fast_daylight:
        from daylight_replay import fit_daylight
        return fit_daylight(job, layout, months, blend)

    tile = job.core
    generate = historical_weather(job, layout, months)
    seasonal = {name: fit_season(tile, name, name != "tas") for name in THERMAL}

    def maximum(first, dates):
        _, raw = next(generate(first, ("historical-pattern",)))
        chosen = {name: raw[name][:, dates] for name in THERMAL}
        fitted = response_weather(chosen, seasonal, tile, tuple(f[dates] for f in layout), first, True)
        return fitted["tasmax"], fitted["tas"]

    return maximum


def tile_run(job, field, modes, years, replay, region_only=False, fast_daylight=False):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    receipt = tile.output / f"{stem}-{field}-check.json"
    paths = {mode: tile.output / f"{stem}-{field}-{mode}.nc" for mode in modes}
    if receipt.is_file() and all(path.is_file() for path in paths.values()):
        return read(receipt)
    started = time.monotonic()
    chosen = list(COLUMNS[field])
    complete = reference(tile.target, [tile.first_row])[chosen]
    if region_only:
        area = native_regions()[tile.latitude_slots[:, None], tile.longitude_slots]
        active = area.any(axis=0)
        if not active.any():
            for path in paths.values():
                write_indices(complete, path)
            item = {"target": tile.target, "field": field, "training": list(tile.training), "row": tile.first_row,
                    "members": tile.options[0].members, "exact_v13_replay": False, "index_years_used": years,
                    "fit_seconds": 0., "seconds": time.monotonic() - started, "active_grid_cells": 0}
            record(receipt, item)
            return item
        tile = replace(tile, longitude_slots=tile.longitude_slots[active], longitude=tile.longitude[active])
        job = replace(job, core=tile)
    else:
        active = np.ones(len(tile.longitude), dtype=bool)
        area = np.ones((len(tile.latitude), len(tile.longitude)), dtype=bool)
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    regions = region_grid()[0][tile.latitude_slots[:, None], tile.longitude_slots]
    goal = learn(tile, regions, field)
    generate = bank(job, field, layout, months, blend, fast_daylight=fast_daylight)
    members = tile.options[0].members
    tally = None
    for first in range(0, members, tile.batch):
        values, _ = generate(first, ANCHOR_DAYS)
        counts = observe(values, field)
        tally = counts if first == 0 else tally + counts
    parameters = solve(tile, goal, tally / members, modes)
    training = time.monotonic() - started
    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)[[field]]
    weather_dates = np.arange(365, len(calendar))
    coordinates = {"time": calendar.values[weather_dates], "lat": tile.latitude, "lon": tile.longitude}
    outputs = {}

    def accumulate(mode, values):
        daily = xr.Dataset({field: (DIMENSIONS, values)}, coords=coordinates)
        indices = equivalent_annual_indices(daily, history, group_years=years, columns=chosen)
        value = indices.fillna(0).astype(np.float64).sum("realization")
        outputs[mode] = outputs[mode] + value if mode in outputs else value

    for first in range(0, members, tile.batch):
        original, mean = generate(first, weather_dates)
        if replay:
            accumulate(CONTROL, original)
        for name in modes:
            daily = alter(original, mean, parameters[name], blend, weather_dates, field)
            wrong_order = daily > mean if field == "tasmin" else daily < mean
            if not np.isfinite(daily).all() or wrong_order.any():
                raise ValueError(f"Invalid {field} daily weather in {tile.target} row {tile.first_row}")
            accumulate(name, daily)
    prior = complete.isel(lon=np.flatnonzero(active))
    if replay:
        verified = (outputs.pop(CONTROL) / members).astype(np.float32).transpose("time", "lat", "lon")
        xr.testing.assert_equal(verified, prior.isel(time=slice(1, None)))
    for name, path in paths.items():
        resulting = (outputs[name] / members).astype(np.float32)
        out = xr.concat([prior.isel(time=[0]), resulting], dim="time").transpose("time", "lat", "lon")
        if region_only:
            expanded = complete.copy(deep=True)
            for code in chosen:
                original = expanded[code].values
                original[:, :, active] = np.where(area[:, active], out[code].values, original[:, :, active])
            out = expanded
        write_indices(out[chosen], path)
    results = {"target": tile.target, "field": field, "training": list(tile.training), "row": tile.first_row,
               "members": members, "exact_v13_replay": replay, "index_years_used": years,
               "active_grid_cells": int(area.sum()), "fast_daylight_replay": field == "tasmax" and fast_daylight,
               "fit_seconds": training, "seconds": time.monotonic() - started,
               "mean_absolute_adjustments_kelvin": {name: abs(v).mean(axis=(0, 1)).tolist() for name, v in parameters.items()}}
    record(receipt, results)
    return results


def variants(branches):
    for field, mode in branches:
        yield f"{field}/{mode}", ((field, mode),)
    if set(field for field, _ in branches) == set(FIELDS):
        present = [[mode for source, mode in branches if source == field] for field in FIELDS]
        for first, second in product(*present):
            yield f"tasmin/{first}+tasmax/{second}", (("tasmin", first), ("tasmax", second))


def compare(case, config, directory, partial=False):
    rows = config["tile_rows"]
    latitude, longitude, mask, weight, regions = geography(config)
    if not partial and (mask.sum() != 1746 or regions != 46):
        raise ValueError(f"{case} has a different grid from V13")
    truth = tile_files(baseline_paths(case)[-1], "truth", rows)
    prior = reference(case, rows)
    branches = {(field, mode): tile_files(directory, f"{field}-{mode}", rows)
                for field, modes in config["threshold_branches"].items() for mode in modes}
    for (field, _), weather in branches.items():
        xr.testing.assert_equal(prior[list(COLUMNS[field])].isel(time=[0]), weather.isel(time=[0]))
    forecasts = {CONTROL: prior}
    for label, modes in variants(branches):
        fitted = [branches[pair] for pair in modes]
        revised = [code for field, _ in modes for code in COLUMNS[field]]
        forecasts[label] = xr.merge([prior.drop_vars(revised), *fitted], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    previous = read(V13 / "night-cold-validation/run.json")["folds"][case]["scores"]
    result = {}
    for start, stop in PERIODS:
        period = f"{start}-{stop}"
        select = slice(f"{start}-01-01", f"{stop}-01-01")
        actual = truth.sel(time=select)
        scores = {name: sampled_score(actual, estimate.sel(time=select), latitude, longitude)
                  for name, estimate in forecasts.items()}
        if not partial:
            pinned = previous[period][V13_MODEL]
            np.testing.assert_allclose([scores[CONTROL][code] for code in pinned], list(pinned.values()),
                                       rtol=0., atol=1.e-8)
        changed = {code for field, _ in branches for code in COLUMNS[field]}
        print(case, period, {name: {code: round(points[code] - scores[CONTROL][code], 9)
                                    for code in (*sorted(changed), "nNSE")} for name, points in scores.items()},
              flush=True)
        result[period] = scores
    return {"scores": result, "land_cells": int(mask.sum()), "regions": regions}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO, "validate"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fields", choices=FIELDS, nargs="+", default=FIELDS)
    p.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--rows", type=int, nargs="+")
    p.add_argument("--replay-rows", type=int, nargs="*", default=[])
    p.add_argument("--index-years", type=int, default=85)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--regions-only", action="store_true")
    p.add_argument("--fast-daylight", action="store_true")
    p.add_argument("--daylight-mode", choices=MODES)
    args = p.parse_args()
    if (args.workers < 1 or args.index_years < 1 or len(set(args.modes)) != len(args.modes)
            or len(set(args.fields)) != len(args.fields)):
        p.error("Use positive worker and year counts and distinct fields and models")
    if (args.regions_only or args.fast_daylight or args.daylight_mode) and args.case != TEST_SCENARIO:
        p.error("Validation uses the original executor and full paired grid")
    mode_for = {name: tuple(args.modes) for name in args.fields}
    if args.daylight_mode:
        if "tasmax" not in mode_for:
            p.error("The daytime model override requires the daily maximum")
        mode_for["tasmax"] = (args.daylight_mode,)
    faster = {}
    if args.fast_daylight:
        code = digest(HERE / "daylight_replay.py")
        evidence = HERE / "daylight-replay.json"
        paired = read(evidence)
        if (paired["source_sha256"] != code or not all(paired["comparisons"][name]["exact"]
                                                      for name in (TEST_SCENARIO, "ssp126"))):
            raise ValueError("The accelerated daytime weather does not have a matching independent replay")
        faster = {"daylight_replay.py": code, "daylight-replay.json": digest(evidence)}
    cases = TRAIN_SCENARIOS if args.case == "validate" else (args.case,)
    config, outputs, tasks = {}, {}, {}
    for case in cases:
        output = (args.out / case if args.case == "validate" else args.out).resolve()
        output.mkdir(parents=True, exist_ok=True)
        jobs, settings = matching(case, output, args.rows, (), args.index_years, args.replay_rows)
        stamps = {field: {name: read(CACHE / name / f"{field}.json")
                          for name in (HISTORY, *settings["train"])} for field in args.fields}
        for field, sources in stamps.items():
            if case in sources or any(meta["case"] != name or meta["field"] != field
                                      or meta["release"] != settings["release"] for name, meta in sources.items()):
                raise ValueError("Threshold archive does not match the training split")
        settings.update(threshold_archives=stamps, threshold_branches={name: list(modes) for name, modes in mode_for.items()},
                        threshold_sources={name: digest(HERE / name) for name in SOURCES})
        if args.regions_only:
            settings["regional_application"] = region_fingerprint()
        if args.fast_daylight:
            settings["daylight_fast_replay"] = faster
        old = output / "configuration.json"
        if old.is_file() and read(old) != settings:
            raise ValueError(f"{case} already has incompatible output")
        record(old, settings)
        config[case], outputs[case], tasks[case] = settings, output, jobs
    work = [(job, field) for group in zip(*tasks.values(), strict=True) for field in args.fields for job in group]
    started = time.monotonic()
    workers = safe_workers(args.workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        active = [pool.submit(tile_run, job, field, mode_for[field], args.index_years,
                              job.core.first_row in args.replay_rows, args.regions_only, args.fast_daylight)
                  for job, field in work]
        for order, done in enumerate(as_completed(active), 1):
            print(f"{order}/{len(active)}", done.result(), flush=True)
    folds = {case: compare(case, config[case], outputs[case], args.rows is not None)
             for case in cases if case != TEST_SCENARIO}
    record(args.out / "run.json", {"configuration": config, "folds": folds, "workers": workers,
                                  "elapsed_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
