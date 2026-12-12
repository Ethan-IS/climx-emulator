"""Train and compare daily rainfall calibration against the frozen V17 rainfall."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from v18_reference import (
    HERE, RAIN, TEST_SCENARIO, TRAIN_SCENARIOS, compare, configuration, control, digest,
    read, record, tile_files,
)
from run_v17 import (
    DIMENSIONS, MonthBlend, Months, area_subset, calendar_layout, equivalent_annual_indices,
    history_for, indices_xclim, projected_calendar, safe_workers, stitched, write_indices,
)
from calibrate_spells import adjust
from initial_baseline import fitting_first_year
from rain_spells import seasons, summarize
from region_initialization import apply as initialize, fit_region_gate
from prepare_v7 import region_grid
from run_native_v10 import INPUT
from run_v9 import rain_baseline
from seasonal_rain import daily_calendar, fit
from regional_temperature import ANCHORS
from storm_response import MODES, apply_rain, rain_offsets

BASELINE = "daily-replay"


def inherited(job, layout, months, blend):
    tile = job.core
    members = tile.options[0].members
    prepared = rain_baseline(job, layout, months)
    seasonal = layout[0] * 4 + seasons(layout[2])
    summaries = {}
    for first in range(0, members, tile.batch):
        raw = prepared(first)
        for key, slots, length in (("seasonal", seasonal, 86 * 4), ("monthly", months.daily_slots, 86 * 12)):
            summary = summarize(raw, slots, length)
            if key not in summaries:
                summaries[key] = summary
            else:
                summaries[key] += summary
    seasonal_rain, _, _ = fit(tile, summaries.pop("seasonal"), members, "seasonal")
    monthly_rain, _, phases = fit(tile, summaries.pop("monthly"), members, "monthly")

    def generate(first):
        raw = prepared(first)
        wet = adjust(raw, seasonal, seasonal_rain, 1., 1.)
        return daily_calendar(raw, wet, monthly_rain, phases, blend)

    return generate


def initial_weather(job, layout, months, gates):
    tile = job.core
    groups = region_grid()[0][tile.latitude_slots[:, None], tile.longitude_slots]
    source = {
        name: np.load(INPUT / f"{name}-2015.npy", mmap_mode="r")[:, :, tile.latitude_slots[:, None], tile.longitude_slots]
        for name in tile.training
    }
    forecast = fitting_first_year(job, layout, months)
    return {first: initialize(fields, first, source, gates, groups, tile.options[0].members)["pr"]
            for first, fields in forecast.items()}


def project(job, modes, years, gates, audit):
    uncut = job
    original = job.core
    stem = f"tile-{original.first_row:03d}"
    out = original.output
    receipt = out / f"{stem}-v18.json"
    paths = {mode: out / f"{stem}-{mode}.nc" for mode in modes}
    if receipt.is_file() and all(path.is_file() for path in paths.values()):
        return read(receipt)
    begin = time.monotonic()
    base = control(original.target, [original.first_row])[list(RAIN)]
    job, area, active = area_subset(job)
    tile = job.core
    members = tile.options[0].members
    proof = {"target": tile.target, "row": tile.first_row, "members": members,
             "training": list(tile.training), "modes": list(modes), "active_cells": int(area.sum()),
             "official": True, "exact_v17_replay": False}
    if not active.any():
        for path in paths.values():
            write_indices(base, path)
        proof["seconds"] = time.monotonic() - begin
        record(receipt, proof)
        return proof

    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    source = inherited(job, layout, months, blend)
    batches = range(0, members, tile.batch)
    month_anchors = np.full(86, -1, dtype=np.int64)
    month_anchors[ANCHORS] = np.arange(len(ANCHORS))
    selected = month_anchors[layout[0]]
    slots = np.where(selected >= 0, selected * 12 + layout[2], -1)
    summaries = None
    for first in batches:
        part = summarize(source(first), slots, len(ANCHORS) * 12)
        summaries = part if summaries is None else summaries + part
    divisor = (len(ANCHORS), 12, len(tile.latitude), len(tile.longitude), -1)
    parameters = rain_offsets(tile, (summaries / members).reshape(divisor), blend)

    # The archived first-year fit uses the original row-and-longitude layout.
    # Apply the AR6 selection after reconstructing those member forecasts.
    initialized = {first: weather[..., active]
                   for first, weather in initial_weather(uncut, layout, months, gates).items()}
    replay_control = tile.validation or audit
    proof["fit_seconds"] = time.monotonic() - begin
    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)[["pr"]]
    coordinates = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    totals = {}

    def measure(mode, weather):
        if not np.isfinite(weather).all() or weather.min() < 0.:
            raise ValueError(f"Unphysical rain in {tile.target} row {tile.first_row}")
        daily = xr.Dataset({"pr": (DIMENSIONS, weather)}, coords=coordinates)
        annual = equivalent_annual_indices(daily, history, group_years=years, columns=RAIN)
        subtotal = annual.fillna(0).astype(np.float64).sum("realization")
        totals[mode] = totals[mode] + subtotal if mode in totals else subtotal

    for first in batches:
        raw = source(first)
        if replay_control:
            measure(BASELINE, raw)
        for mode in modes:
            revised = apply_rain(raw, parameters, mode)
            revised[:, :365] = initialized[first]
            measure(mode, revised)

    earlier = base.isel(lon=np.flatnonzero(active)).isel(time=[0])

    def predicted(mode):
        return (totals[mode] / members).astype(np.float32).transpose("time", "lat", "lon")[list(RAIN)]

    if replay_control:
        replay = xr.concat((earlier, predicted(BASELINE).isel(time=slice(1, None))), dim="time")
        xr.testing.assert_equal(stitched(base, replay, area, active), base)
        proof["exact_v17_replay"] = True
    for mode, path in paths.items():
        updated = predicted(mode)
        xr.testing.assert_equal(updated.isel(time=[0]), earlier)
        write_indices(stitched(base, updated, area, active), path)
    proof["seconds"] = time.monotonic() - begin
    record(receipt, proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("validate", *TRAIN_SCENARIOS, TEST_SCENARIO))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--index-years", type=int, default=85)
    parser.add_argument("--replay-rows", nargs="*", type=int, default=[])
    args = parser.parse_args()
    started = time.monotonic()
    cases = TRAIN_SCENARIOS if args.case == "validate" else (args.case,)
    settings, paths, work = {}, {}, []
    for case in cases:
        result = (args.out / case).resolve()
        result.mkdir(parents=True, exist_ok=True)
        jobs, conf, _, _ = configuration(case, result, args)
        safety = fit_region_gate(tuple(conf["train"]), INPUT)
        conf.update(modes=list(args.modes), official=True, v18_sources={name: digest(HERE / name) for name in (
            "run_rain.py", "storm_response.py", "local_response.py", "v18_reference.py",
        )})
        stamp = result / "rain-v18-configuration.json"
        if stamp.is_file() and read(stamp) != conf:
            raise ValueError(f"Incompatible run at {result}")
        record(stamp, conf)
        settings[case], paths[case] = conf, result
        for item in jobs:
            work.append((item, tuple(args.modes), args.index_years, safety, item.core.first_row in args.replay_rows))
    work.sort(key=lambda item: item[0].core.first_row)
    workers = safe_workers(args.workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(project, *task) for task in work]
        for done, future in enumerate(as_completed(tasks), 1):
            print(f"{done}/{len(tasks)}", future.result(), flush=True)
    results = {}
    for case in cases:
        if case != TEST_SCENARIO:
            conf = settings[case]
            forecast = {mode: tile_files(paths[case], mode, conf["tile_rows"]) for mode in args.modes}
            results[case] = compare(case, conf, forecast, args.rows is None)
    record(args.out / "run.json", {"configuration": settings, "folds": results, "workers": workers,
                                   "elapsed_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
