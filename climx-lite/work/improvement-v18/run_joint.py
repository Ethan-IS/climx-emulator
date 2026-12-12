"""Recompute the selected temperature model with one physically consistent daily state."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter1d

from v18_reference import (
    HERE, LOWER, UPPER, TEST_SCENARIO, THERMAL, TRAIN_SCENARIOS, compare, configuration,
    control, digest, read, record, tile_files,
)
from run_thermal import (
    DIMENSIONS, MonthBlend, Months, area_subset, calendar_layout, equivalent_annual_indices, history_for,
    indices_xclim, inherited, projected_calendar, safe_workers, stitched, write_indices,
)
from local_response import THERMAL_MODES, anchor_sum, correction, expected_months, temperature_response
from persistence import fit_filter, revise

KEEP = "v17"
PERSIST = "daily-persistence"
MODES = (KEEP, *THERMAL_MODES, PERSIST)
FINAL = "coherent-temperature"
THERMOMETERS = ("tasmin", "tas", "tasmax")
WIDTH_K = .27


def supported_years(tile):
    """Temper the response when the projected climate is outside matched training climates."""
    forecast = gaussian_filter1d(tile.state.projected, 4., mode="nearest")
    sources = np.stack([gaussian_filter1d(tile.state.training[key], 4., mode="nearest")
                        for key in tile.training])
    outside = np.maximum(sources.min(axis=0) - forecast, forecast - sources.max(axis=0)).clip(0.)
    return np.exp(-.5 * (outside / WIDTH_K) ** 2).astype(np.float32)


def fit_locations(tile, law, modes, generators, blend, dates):
    """Learn only the location changes called for by the selected daily model."""
    members = tile.options[0].members
    source = {"tasmin": (LOWER, 0), "tas": (LOWER, 1), "tasmax": (UPPER, 0)}
    amounts = {}
    for section, generator in generators.items():
        requested = tuple(key for key, address in source.items() if address[0] == section and key in law)
        if requested:
            totals = dict.fromkeys(requested)
            for first in range(0, members, tile.batch):
                weather = generator(first, anchor=True)
                for field in requested:
                    samples = anchor_sum(weather[source[field][1]])
                    totals[field] = samples if totals[field] is None else totals[field] + samples
            for field, baseline in totals.items():
                model = law[field]
                fitted = expected_months(tile, field, modes)
                shift = correction(fitted, baseline / members, modes.climate, (model,))[model]
                amounts[field] = blend.apply(shift, dates)
    return amounts


def project(job, low_phase, high_phase, low_bias, high_bias, choices, tolerance, with_control, partition):
    original = job.core
    stem = f"tile-{original.first_row:03d}"
    path = original.output / f"{stem}-{FINAL}.nc"
    stamp = original.output / f"{stem}-v18.json"
    if path.is_file() and stamp.is_file():
        return read(stamp)
    start = time.monotonic()
    base = control(original.target, [original.first_row])[list(THERMAL)]
    job, area, active = area_subset(job)
    tile = job.core
    members = tile.options[0].members
    data = {"scenario": tile.target, "row": tile.first_row, "training": list(tile.training),
            "active_cells": int(area.sum()), "members": members, "official": True, "choices": choices,
            "exact_v17_replay": False, "daily_extrema_valid": True}
    if not active.any():
        write_indices(base, path)
        data["seconds"] = time.monotonic() - start
        record(stamp, data)
        return data

    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    dates = np.arange(365, len(calendar))
    low = inherited(job, LOWER, low_phase, low_bias, layout, months, blend, dates)
    high = inherited(job, UPPER, high_phase, high_bias, layout, months, blend, dates)
    generators = {LOWER: low, UPPER: high}
    laws = dict(zip(THERMOMETERS, choices, strict=True))
    location = {key: model for key, model in laws.items() if model in THERMAL_MODES}
    shifts = fit_locations(tile, location, temperature_response(tile), generators, blend, dates) if location else {}
    filters = {field: fit_filter(tile, generators[section], field, months)
               for field, section in (("tasmin", LOWER), ("tasmax", UPPER)) if laws[field] == PERSIST}
    support = supported_years(tile) if tolerance else np.ones(86, dtype=np.float32)
    power = support[layout[0][dates], None, None]
    data["response_support_mean"] = float(np.mean(support[1:-1]))
    data["fit_seconds"] = time.monotonic() - start

    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)[["tasmin", "tasmax"]]
    coordinate = {"time": calendar.values[dates], "lat": tile.latitude, "lon": tile.longitude}
    sums = {}

    def measure(mode, lower, average, upper):
        exactly = {"tasmin": (DIMENSIONS, lower), "tas": (DIMENSIONS, average), "tasmax": (DIMENSIONS, upper)}
        daily = xr.Dataset(exactly, coords=coordinate)
        values = equivalent_annual_indices(daily, history, group_years=partition, columns=THERMAL)
        subtotal = values.fillna(0).astype(np.float64).sum("realization").transpose("time", "lat", "lon")
        sums[mode] = sums[mode] + subtotal if mode in sums else subtotal

    mean_difference = 0.
    clipped_lower, clipped_upper = 0, 0
    for first in range(0, members, tile.batch):
        minimum, average = low(first)
        maximum, other_mean = high(first)
        mean_difference = max(mean_difference, float(np.max(np.abs(average - other_mean))))
        if with_control:
            measure(KEEP, minimum, average, maximum)
        temperature = average + shifts["tas"] * power if "tas" in shifts else average
        fields = {}
        for field, weather in (("tasmin", minimum), ("tasmax", maximum)):
            if field in filters:
                calibrated = revise(weather, average, filters[field], months, blend, dates, field == "tasmin")
                fields[field] = weather + power * (calibrated - weather) if tolerance else calibrated
            else:
                fields[field] = weather + shifts[field] * power if field in shifts else weather
        clipped_lower += int(np.count_nonzero(fields["tasmin"] > temperature))
        clipped_upper += int(np.count_nonzero(fields["tasmax"] < temperature))
        lower = np.minimum(fields["tasmin"], temperature)
        upper = np.maximum(fields["tasmax"], temperature)
        if not (np.isfinite(lower).all() and np.isfinite(temperature).all() and np.isfinite(upper).all()):
            raise ValueError("A daily temperature forecast is non-finite")
        measure(FINAL, lower, temperature, upper)

    earlier = base.isel(lon=np.flatnonzero(active)).isel(time=[0])

    def finish(key):
        values = (sums[key] / members).astype(np.float32).transpose("time", "lat", "lon")[list(THERMAL)]
        return stitched(base, xr.concat((earlier, values), dim="time"), area, active)

    if with_control:
        xr.testing.assert_equal(finish(KEEP), base)
        data["exact_v17_replay"] = True
    data.update(max_difference_of_baseline_means_K=mean_difference, daily_lower_clips=clipped_lower,
                daily_upper_clips=clipped_upper, seconds=time.monotonic() - start)
    write_indices(finish(FINAL), path)
    record(stamp, data)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("validate", *TRAIN_SCENARIOS, TEST_SCENARIO))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lower", choices=MODES, default="seasonal-location")
    p.add_argument("--mean", choices=(KEEP, *THERMAL_MODES), default="seasonal-location")
    p.add_argument("--upper", choices=MODES, default="seasonal-location")
    p.add_argument("--support", action="store_true")
    p.add_argument("--rows", type=int, nargs="+")
    p.add_argument("--replay-rows", type=int, nargs="*", default=[])
    p.add_argument("--index-years", type=int, default=85)
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    start = time.monotonic()
    cases = TRAIN_SCENARIOS if args.case == "validate" else (args.case,)
    models = [args.lower, args.mean, args.upper]
    paths, configs, tasks = {}, {}, []
    for case in cases:
        out = (args.out / case).resolve()
        out.mkdir(parents=True, exist_ok=True)
        upper = out / "upper"
        upper.mkdir(exist_ok=True)
        jobs, settings, low_bias, low_phase = configuration(case, out, args, LOWER)
        _, day_settings, high_bias, high_phase = configuration(case, upper, args, UPPER)
        settings.update(choices=models, use_forcing_support=args.support, official=True,
                        upper_input=day_settings["v17_input"],
                        v18_sources={source: digest(HERE / source) for source in (
                            "run_joint.py", "run_thermal.py", "local_response.py", "persistence.py", "v18_reference.py",
                        )})
        stamp = out / "v18-configuration.json"
        if stamp.is_file() and read(stamp) != settings:
            raise ValueError(f"Different inputs were previously used at {out}")
        record(stamp, settings)
        configs[case], paths[case] = settings, out
        for job in jobs:
            tasks.append((job, low_phase, high_phase, low_bias, high_bias, models, args.support,
                          job.core.first_row in args.replay_rows, args.index_years))
    tasks.sort(key=lambda item: item[0].core.first_row, reverse=True)
    workers = safe_workers(args.workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        work = [pool.submit(project, *task) for task in tasks]
        for i, result in enumerate(as_completed(work), 1):
            item = result.result()
            print(f"{i}/{len(work)} {item}", flush=True)
    scores = {}
    for case in cases:
        if case != TEST_SCENARIO:
            con = configs[case]
            scores[case] = compare(case, con, {FINAL: tile_files(paths[case], FINAL, con["tile_rows"])},
                                   args.rows is None)
    record(args.out / "run.json", {"configuration": configs, "folds": scores, "workers": workers,
                                   "elapsed_seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
