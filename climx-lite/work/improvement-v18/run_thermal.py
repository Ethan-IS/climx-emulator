"""Validate and reproduce V18 temperature weather at the V17 resolution."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr
from numba import njit

from v18_reference import (
    COLUMNS, HERE, LOWER, UPPER, TEST_SCENARIO, TRAIN_SCENARIOS, compare, configuration,
    control, digest, read, record, tile_files,
)
from run_v17 import (
    DIMENSIONS, FIELD, MonthBlend, Months, apply, area_subset, blend_freezing,
    calendar_layout, dataset_screen, equivalent_annual_indices, geography, history_for,
    indices_xclim, learn, measured, projected_calendar, refit, safe_workers,
    seasonal_offsets, stitched, v14_bank, write_indices,
)
from run_v16 import independent_control
from night_evolution import COMBINED
from night_pathway import SHAPE
from day_thresholds_v15 import low_warming_weight
from local_response import THERMAL_MODES, anchor_sum, correction, expected_months, temperature_response
from regional_temperature import ANCHOR_DAYS
from prepare_v7 import region_grid

SECTIONS = (LOWER, UPPER)
GROUPS = {LOWER: (*COLUMNS, "GSL"), UPPER: ("SU", "ID", "TXx", "WSDI")}
CONTROL = "daily-replay"


def inherited(job, section, phase, bias, layout, months, blend, valid_dates):
    tile = job.core
    field = "tasmin" if section == LOWER else "tasmax"
    bank = v14_bank(job, field, layout, months, blend)
    members = tile.options[0].members
    weight = low_warming_weight(tile)
    shape = len(tile.latitude), len(tile.longitude)
    zeros = np.zeros((86 * 12, shape[0] * shape[1], 2), dtype=np.float32)

    def offsets(dates):
        fixed = seasonal_offsets(tile, bias, blend, dates, field)
        alpha = (1.0 - phase.for_day(layout[0][dates]))[:, None, None]
        return fixed[field] * alpha, fixed["tas"] * alpha

    anchor_offsets = offsets(ANCHOR_DAYS)
    daily_offsets = offsets(valid_dates)

    def raw(first, dates, fixed):
        source, mean = bank.generate(first, dates)
        return independent_control(source, mean, *fixed, section, zeros, blend, dates, weight)

    if section == LOWER:
        projected = [raw(first, ANCHOR_DAYS, anchor_offsets)[0] for first in range(0, members, tile.batch)]
        current, counts = measured(np.concatenate(projected))
        del projected
        geographic = region_grid()[0][tile.latitude_slots[:, None], tile.longitude_slots]
        modes = (COMBINED, SHAPE)
        goals = learn(tile, geographic, modes)
        fits = refit(tile, goals, current, counts, bank.goals, modes)
        natural = 1.0 - weight

        def generate(first, anchor=False):
            dates, fixed = (ANCHOR_DAYS, anchor_offsets) if anchor else (valid_dates, daily_offsets)
            source, mean = raw(first, dates, fixed)
            corrected = apply(source, mean, fits[COMBINED], blend, dates)
            spread = apply(source, mean, fits[SHAPE], blend, dates) if natural else source
            flat = (*source.shape[:2], shape[0] * shape[1])
            weather = blend_freezing(source.reshape(flat), corrected.reshape(flat), spread.reshape(flat),
                                     mean.reshape(flat), natural)
            return weather.reshape(source.shape), mean
    else:
        def generate(first, anchor=False):
            return raw(first, ANCHOR_DAYS, anchor_offsets) if anchor else raw(first, valid_dates, daily_offsets)
    return generate


@njit(cache=True)
def daytime_indices(temperature, threshold):
    members, days, cells = temperature.shape
    years = (days + 364) // 365
    totals = np.zeros((years, cells, 4), dtype=np.float64)
    for member in range(members):
        for year in range(years):
            start = year * 365
            end = min(start + 365, days)
            hottest = np.full(cells, 180.0, dtype=np.float32)
            spell = np.zeros(cells, dtype=np.int32)
            for date in range(start, end):
                for cell in range(cells):
                    temperature_today = temperature[member, date, cell]
                    totals[year, cell, 0] += temperature_today > np.float32(298.15)
                    totals[year, cell, 1] += temperature_today < np.float32(273.15)
                    hottest[cell] = max(hottest[cell], temperature_today)
                    if temperature_today > threshold[date - start, cell]:
                        spell[cell] += 1
                    else:
                        if spell[cell] >= 6:
                            totals[year, cell, 3] += spell[cell]
                        spell[cell] = 0
            for cell in range(cells):
                totals[year, cell, 2] += hottest[cell]
                if spell[cell] >= 6:
                    totals[year, cell, 3] += spell[cell]
    return totals


def screen_output(section, weather, limit, calendar, lat, lon):
    if section == LOWER:
        return dataset_screen(weather, limit, calendar, lat, lon)
    result = daytime_indices(weather.reshape(*weather.shape[:2], -1), limit)
    values = result.reshape(len(calendar), len(lat), len(lon), 4)
    return xr.Dataset(
        {key: (("time", "lat", "lon"), values[..., j]) for j, key in enumerate(GROUPS[section])},
        coords={"time": calendar, "lat": lat, "lon": lon},
    )


def project(job, section, phase, bias, modes, group_years, official, audit, mean_control=False):
    original = job.core
    stem = f"tile-{original.first_row:03d}"
    folder = original.output
    note = folder / f"{stem}-v18.json"
    paths = {name: folder / f"{stem}-{name}.nc" for name in modes}
    if note.is_file() and all(path.is_file() for path in paths.values()):
        return read(note)
    started = time.monotonic()
    chosen = GROUPS[section]
    base = control(original.target, [original.first_row])[list(chosen)]
    job, area, active = area_subset(job)
    tile = job.core
    members = tile.options[0].members
    receipt = {"row": tile.first_row, "target": tile.target, "section": section, "training": list(tile.training),
               "members": members, "active_cells": int(area.sum()), "official": official,
               "official_sample_replay": False, "modes": list(modes)}
    if not active.any():
        for path in paths.values():
            write_indices(base, path)
        receipt["seconds"] = time.monotonic() - started
        record(note, receipt)
        return receipt
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    dates = np.arange(365, len(calendar))
    coordinates = {"time": calendar.values[dates], "lat": tile.latitude, "lon": tile.longitude}
    generator = inherited(job, section, phase, bias, layout, months, blend, dates)
    field = "tasmin" if section == LOWER else "tasmax"
    batches = range(0, members, tile.batch)

    before = {}
    for first in batches:
        weather, mean = generator(first, anchor=True)
        fields = [(field, weather)]
        if section == LOWER and not mean_control:
            fields.append(("tas", mean))
        for key, values in fields:
            now = anchor_sum(values)
            before[key] = before[key] + now if key in before else now
    learned = temperature_response(tile)
    offsets = {}
    for key, values in before.items():
        target = expected_months(tile, key, learned)
        offsets[key] = {name: blend.apply(shift, dates)
                        for name, shift in correction(target, values / members, learned.climate, modes).items()}
    receipt["fitted_mean_absolute_kelvin"] = {
        key: {mode: float(np.abs(shift).mean()) for mode, shift in daily.items()}
        for key, daily in offsets.items()
    }
    receipt["fit_seconds"] = time.monotonic() - started
    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)[[field]]
    limit = None
    if not official:
        percentile = 10. if section == LOWER else 90.
        values = indices_xclim._percentile_threshold(field, percentile, history, indices_xclim.DEFAULT_BASE_PERIOD)
        limit = np.ascontiguousarray(values.transpose("dayofyear", "lat", "lon").values.reshape(365, -1))
    totals = {}

    def measure(name, weather, average, fast):
        data = {field: (DIMENSIONS, weather)}
        if section == LOWER:
            data["tas"] = (DIMENSIONS, average)
        daily = xr.Dataset(data, coords=coordinates)
        if not fast:
            full = equivalent_annual_indices(daily, history, group_years=group_years, columns=chosen)
            return full.fillna(0).astype(np.float64).sum("realization").transpose("time", "lat", "lon")
        output = screen_output(section, weather, limit, base.time.values[1:], tile.latitude, tile.longitude)
        if section == LOWER:
            gsl = equivalent_annual_indices(daily[["tas"]], history, group_years=group_years, columns=("GSL",))
            output["GSL"] = gsl["GSL"].fillna(0).astype(np.float64).sum("realization").transpose("time", "lat", "lon")
        return output

    for first in batches:
        values, average = generator(first)
        result = measure(CONTROL, values, average, fast=not official)
        totals[CONTROL] = totals[CONTROL] + result if CONTROL in totals else result
        if audit and first == 0 and not official:
            official_base = measure(CONTROL, values, average, fast=False)
            xr.testing.assert_equal(result[list(chosen)], official_base[list(chosen)])
            receipt["official_sample_replay"] = True
        for name in modes:
            mean = average + offsets["tas"][name] if "tas" in offsets else average
            shifted = values + offsets[field][name]
            enforce = np.minimum if section == LOWER else np.maximum
            enforce(shifted, mean, out=shifted)
            if not np.isfinite(shifted).all() or not np.isfinite(mean).all():
                raise ValueError(f"Non-finite {name} daily temperatures at {tile.target} row {tile.first_row}")
            sub = measure(name, shifted, mean, fast=not official)
            if audit and first == 0 and not official:
                official_new = measure(name, shifted, mean, fast=False)
                xr.testing.assert_equal(sub[list(chosen)], official_new[list(chosen)])
            totals[name] = totals[name] + sub if name in totals else sub

    def finish(name):
        prediction = (totals[name] / members).astype(np.float32).transpose("time", "lat", "lon")[list(chosen)]
        earlier = base.isel(lon=np.flatnonzero(active)).isel(time=[0])
        return stitched(base, xr.concat((earlier, prediction), dim="time"), area, active)

    replay = finish(CONTROL)
    xr.testing.assert_equal(replay, base)
    receipt["exact_v17_replay"] = True
    for name, path in paths.items():
        write_indices(finish(name), path)
    receipt["seconds"] = time.monotonic() - started
    record(note, receipt)
    return receipt


def main():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("case", choices=("validate", TEST_SCENARIO, *TRAIN_SCENARIOS))
    command.add_argument("--out", required=True, type=Path)
    command.add_argument("--sections", nargs="+", choices=SECTIONS, default=SECTIONS)
    command.add_argument("--modes", nargs="+", choices=THERMAL_MODES, default=tuple(THERMAL_MODES))
    command.add_argument("--rows", nargs="+", type=int)
    command.add_argument("--replay-rows", nargs="*", type=int, default=[])
    command.add_argument("--workers", type=int, default=8)
    command.add_argument("--index-years", type=int, default=85)
    command.add_argument("--official", action="store_true")
    command.add_argument("--mean-control", action="store_true")
    args = command.parse_args()
    if args.case == TEST_SCENARIO and not args.official:
        command.error("Use official index generation on SSP2-4.5")
    args.out.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    cases = TRAIN_SCENARIOS if args.case == "validate" else (args.case,)
    folders, configs, work = {}, {}, []
    for case in cases:
        folders[case], configs[case] = {}, {}
        for section in args.sections:
            output = (args.out / case / section).resolve()
            output.mkdir(parents=True, exist_ok=True)
            jobs, settings, bias, phase = configuration(case, output, args, section)
            settings.update(
                modes=list(args.modes), official=args.official, mean_control=args.mean_control,
                v18_sources={name: digest(HERE / name)
                             for name in ("run_thermal.py", "local_response.py", "v18_reference.py")},
            )
            receipt = output / "v18-configuration.json"
            if receipt.is_file() and read(receipt) != settings:
                raise ValueError(f"Cannot reuse {output} with changed settings")
            record(receipt, settings)
            folders[case][section], configs[case][section] = output, settings
            for item in jobs:
                row = item.core.first_row
                work.append((item, section, phase, bias, args.modes, args.index_years, args.official,
                             row in args.replay_rows, args.mean_control))
    work.sort(key=lambda item: item[0].core.first_row, reverse=True)
    workers = safe_workers(args.workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        queued = [pool.submit(project, *item) for item in work]
        for count, complete in enumerate(as_completed(queued), 1):
            print(f"{count}/{len(queued)}", complete.result(), flush=True)

    outcomes = {}
    for case in cases:
        if case == TEST_SCENARIO:
            continue
        config = configs[case][args.sections[0]]
        rows = config["tile_rows"]
        values = {}
        for name in args.modes:
            sections = {section: tile_files(path, name, rows) for section, path in folders[case].items()}
            for section, forecast in sections.items():
                values[f"{section}/{name}"] = forecast
            if len(sections) > 1:
                values[name] = xr.merge(list(sections.values()), join="exact")
        outcomes[case] = compare(case, config, values, args.rows is None)
    record(args.out / "run.json", {"configuration": configs, "folds": outcomes,
                                   "workers": workers, "elapsed_seconds": time.monotonic() - begin})


if __name__ == "__main__":
    main()
