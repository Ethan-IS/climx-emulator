"""Test and reproduce the persistence calibration against the V17 holdouts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from v18_reference import (
    HERE, LOWER, TEST_SCENARIO, TRAIN_SCENARIOS, compare, configuration, control,
    digest, read, record, tile_files,
)
from run_thermal import (
    DIMENSIONS, GROUPS, SECTIONS, MonthBlend, Months, area_subset, calendar_layout,
    equivalent_annual_indices, history_for, indices_xclim, inherited, projected_calendar,
    safe_workers, screen_output, stitched, write_indices,
)
from persistence import fit_filter, revise

MODE = "daily-persistence"


def project(job, section, phase, bias, partition, official):
    original = job.core
    stem = f"tile-{original.first_row:03d}"
    folder = original.output
    file = folder / f"{stem}-{MODE}.nc"
    stamp = folder / f"{stem}-v18.json"
    if file.is_file() and stamp.is_file():
        return read(stamp)
    start = time.monotonic()
    columns = tuple(key for key in GROUPS[section] if key != "GSL")
    base = control(original.target, [original.first_row])[list(columns)]
    job, area, active = area_subset(job)
    tile = job.core
    total_members = tile.options[0].members
    item = {"scenario": tile.target, "row": tile.first_row, "active_cells": int(area.sum()),
            "training": list(tile.training), "members": total_members, "official": official,
            "exact_v17_replay": False, "official_sample_replay": False, "section": section}
    if active.any():
        calendar = projected_calendar()
        layout = calendar_layout(calendar)
        months = Months.from_calendar(layout[0], layout[2])
        blend = MonthBlend.create(months)
        dates = np.arange(365, len(calendar))
        source = inherited(job, section, phase, bias, layout, months, blend, dates)
        field = "tasmin" if section == LOWER else "tasmax"
        fit = fit_filter(tile, source, field, months)
        item["mean_abs_daily_smoothing"] = float(np.abs(fit.smoothing).mean())
        item["fit_seconds"] = time.monotonic() - start
        indices_xclim._PERCENTILE_CACHE.clear()
        history = history_for(tile)[[field]]
        threshold = None
        if not official:
            values = indices_xclim._percentile_threshold(field, 10. if section == LOWER else 90.,
                                                         history, indices_xclim.DEFAULT_BASE_PERIOD)
            threshold = np.ascontiguousarray(values.transpose("dayofyear", "lat", "lon").values.reshape(365, -1))
        coords = {"time": calendar.values[dates], "lat": tile.latitude, "lon": tile.longitude}

        def measure(raw, fast):
            if fast:
                return screen_output(section, raw, threshold, base.time.values[1:], tile.latitude, tile.longitude)
            daily = xr.Dataset({field: (DIMENSIONS, raw)}, coords=coords)
            computed = equivalent_annual_indices(daily, history, group_years=partition, columns=columns)
            return computed.fillna(0).astype(np.float64).sum("realization").transpose("time", "lat", "lon")

        totals = {}
        for first in range(0, total_members, tile.batch):
            weather, average = source(first)
            remapped = revise(weather, average, fit, months, blend, dates, section == LOWER)
            for key, values in (("v17", weather), (MODE, remapped)):
                result = measure(values, fast=not official)
                if not official and first == 0:
                    xr.testing.assert_equal(result[list(columns)], measure(values, fast=False)[list(columns)])
                    item["official_sample_replay"] = True
                totals[key] = totals[key] + result if key in totals else result

        earlier = base.isel(lon=np.flatnonzero(active)).isel(time=[0])

        def finish(key):
            result = (totals[key] / total_members).astype(np.float32).transpose("time", "lat", "lon")
            return stitched(base, xr.concat((earlier, result), dim="time"), area, active)

        xr.testing.assert_equal(finish("v17"), base)
        item["exact_v17_replay"] = True
        base = finish(MODE)
    write_indices(base, file)
    item["seconds"] = time.monotonic() - start
    record(stamp, item)
    return item


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("validate", *TRAIN_SCENARIOS, TEST_SCENARIO))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--sections", nargs="+", choices=SECTIONS, default=SECTIONS)
    p.add_argument("--rows", type=int, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--index-years", type=int, default=85)
    p.add_argument("--official", action="store_true")
    args = p.parse_args()
    if args.case == TEST_SCENARIO and not args.official:
        p.error("The native forecast uses the official index functions")
    args.replay_rows = []
    start = time.monotonic()
    cases = TRAIN_SCENARIOS if args.case == "validate" else (args.case,)
    settings, jobs, paths = {}, [], {}
    for case in cases:
        settings[case], paths[case] = {}, {}
        for section in args.sections:
            directory = (args.out / case / section).resolve()
            directory.mkdir(parents=True, exist_ok=True)
            work, manifest, bias, phase = configuration(case, directory, args, section)
            manifest.update(official=args.official, mode=MODE, v18_sources={key: digest(HERE / key) for key in (
                "run_persistence.py", "persistence.py", "run_thermal.py", "local_response.py", "v18_reference.py",
            )})
            stamp = directory / "v18-configuration.json"
            if stamp.is_file() and read(stamp) != manifest:
                raise ValueError(f"Cannot reuse {directory} with different inputs")
            record(stamp, manifest)
            settings[case][section], paths[case][section] = manifest, directory
            jobs.extend((item, section, phase, bias, args.index_years, args.official) for item in work)
    jobs.sort(key=lambda work: work[0].core.first_row)
    workers = safe_workers(args.workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        submitted = [pool.submit(project, *item) for item in jobs]
        for index, future in enumerate(as_completed(submitted), 1):
            print(f"{index}/{len(submitted)}", future.result(), flush=True)
    results = {}
    for case in cases:
        if case == TEST_SCENARIO:
            continue
        config = settings[case][args.sections[0]]
        rows = config["tile_rows"]
        outputs = {section: tile_files(directory, MODE, rows) for section, directory in paths[case].items()}
        if len(outputs) > 1:
            outputs["joint"] = xr.merge(list(outputs.values()), join="exact")
        results[case] = compare(case, config, outputs, args.rows is None)
    record(args.out / "run.json", {"configuration": settings, "folds": results, "workers": workers,
                                   "elapsed_seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
