"""Replay the V15 weather with a forcing-based transition of the seasonal temperature bias."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
V15 = HERE.parent / "improvement-v15"
sys.path.insert(0, str(V15))
from day_thresholds_v15 import PROTECTED, choose_maximum, v14_bank
from run_v15 import (
    BRANCHES, CLIMX_INDEX_COLUMNS, DIMENSIONS, LOWER, NORMAL, STATIONARY, TEST_SCENARIO, TRAIN_SCENARIOS,
    UPPER, MonthBlend, Months, area_subset, baseline_paths, cached_bias, calendar_layout, digest,
    equivalent_annual_indices, existing_bias, forecast_setup, full_months, geography, history_for, indices_xclim,
    latest, projected_calendar, read, record, safe_workers, sampled_score, stitched, tile_files, write_indices,
)
from climx_native import sampled_score as official_score
from seasonal_transition import MODES, TAIL_TRANSITION, fit, protect_percentile

VALIDATED = V15 / "v15-validation"
PINNED = VALIDATED / "official-score-replay.json"
CURRENT = "v15"
PERIODS = ((2015, 2100), (2015, 2099), (2015, 2057), (2058, 2099))
REFERENCES = {LOWER: STATIONARY, UPPER: PROTECTED}
SECTIONS = (LOWER, UPPER)
SOURCES = ("seasonal_transition.py", "run_v16.py")


def previous(case, section, rows):
    mode = REFERENCES[section]
    columns = list(BRANCHES[section])
    if case == TEST_SCENARIO:
        return tile_files(V15 / f"v15-native-{section}", f"{section}-{mode}", rows)[columns]
    if section == LOWER or not read(VALIDATED / case / "configuration.json")["weak_warming_weight"]:
        return existing_bias(case, rows)[columns]
    return tile_files(VALIDATED / case, f"{section}-{mode}", rows)[columns]


def original_forecast(case, rows):
    fields = [previous(case, section, rows) for section in SECTIONS]
    untouched = latest(case, rows).drop_vars([name for data in fields for name in data])
    return xr.merge([untouched, *fields], join="exact")[list(CLIMX_INDEX_COLUMNS)]


def calibrated_name(section, mode):
    return f"{section}-{mode}"


def setup(case, folder, args, section):
    base_args = argparse.Namespace(
        rows=args.rows, index_years=args.index_years, replay_rows=args.replay_rows,
        section=section, modes=(REFERENCES[section],), bias_dir=V15 / "native-seasonal-bias",
        reference_daylight=args.reference_daylight,
    )
    jobs, base, bias = forecast_setup(case, folder, base_args)
    tile = jobs[0].core
    control = (V15 / f"v15-native-{section}" if case == TEST_SCENARIO else VALIDATED / case) / "configuration.json"
    prior = read(control)
    compatible = ("model_sources", "v15_sources", "stationary_bias", "train", "members", "batch",
                  "weak_warming_weight", "spatial_support", "longitude_indices", "release")
    if any(base[key] != prior[key] for key in compatible) or not set(base["tile_rows"]).issubset(prior["tile_rows"]):
        raise ValueError(f"{case} {section} differs from the V15 forecast geometry or calibration")
    phases = {mode: fit(tile, base["weak_warming_weight"], mode) for mode in args.modes}
    settings = {
        **base, "sources_v16": {name: digest(HERE / name) for name in SOURCES},
        "control_v15_sha256": digest(control), "holdout_score_sha256": digest(PINNED),
        "temperature_transition": {name: phase.influence.tolist() for name, phase in phases.items()},
        "last_changed_year": {name: 2015 + phase.last_changed_year for name, phase in phases.items()},
        "full_horizon": args.full_horizon,
    }
    token = folder / "v16-configuration.json"
    if token.is_file() and read(token) != settings:
        raise ValueError(f"{folder} contains work from a different V16 run")
    record(token, settings)
    return jobs, settings, bias, phases


def seasonal_offsets(tile, bias, blend, dates, field):
    learned = cached_bias(tile, bias)
    return {name: NORMAL * blend.apply(full_months(learned[name]), dates) for name in (field, "tas")}


def independent_control(raw, mean, field_offset, mean_offset, section, zeros, blend, dates, confidence):
    average = mean + mean_offset
    if section == LOWER:
        return np.minimum(raw + field_offset, average), average
    if not confidence:
        return np.maximum(raw + field_offset, average), average
    return choose_maximum(raw, average, field_offset, zeros, blend, dates, confidence, PROTECTED), average


def branch(job, section, modes, phases, bias, years, replay, full_horizon, fast, confidence):
    original = job.core
    stem = f"tile-{original.first_row:03d}"
    receipt = original.output / f"{stem}-{section}-check.json"
    paths = {name: original.output / f"{stem}-{calibrated_name(section, name)}.nc" for name in modes}
    if receipt.is_file() and all(path.is_file() for path in paths.values()):
        return read(receipt)
    started = time.monotonic()
    complete = previous(original.target, section, [original.first_row])
    job, mask, active = area_subset(job)
    tile = job.core
    columns = list(BRANCHES[section])
    item = {
        "scenario": tile.target, "tile_row": tile.first_row, "members": tile.options[0].members,
        "train": list(tile.training), "section": section, "modes": list(modes),
        "active_cells": int(mask.sum()), "exact_v15_replay": False,
    }
    last = max(phases[name].last_changed_year for name in modes)
    if not active.any() or (not last and not replay):
        for path in paths.values():
            write_indices(complete, path)
        item["elapsed_seconds"] = time.monotonic() - started
        record(receipt, item)
        return item
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    if len(layout[0]) != len(calendar) or len(calendar) <= 365:
        raise ValueError("Unexpected official forecast calendar")
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    field = "tasmin" if section == LOWER else "tasmax"
    bank = v14_bank(job, field, layout, months, blend, fast=fast)
    history = history_for(tile)[[field]]
    indices_xclim._PERCENTILE_CACHE.clear()
    threshold = None
    if TAIL_TRANSITION in modes and phases[TAIL_TRANSITION].last_changed_year:
        percentile = 10. if section == LOWER else 90.
        values = indices_xclim._percentile_threshold(field, percentile, history, indices_xclim.DEFAULT_BASE_PERIOD)
        threshold = np.ascontiguousarray(values.transpose("dayofyear", "lat", "lon").values.reshape(365, -1))
    item["fit_seconds"] = time.monotonic() - started
    stop = int(layout[0][-1]) if replay or full_horizon else last
    dates = np.flatnonzero((layout[0] > 0) & (layout[0] <= stop))
    influence = {mode: phases[mode].for_day(layout[0][dates]) for mode in modes}
    offset = seasonal_offsets(tile, bias, blend, dates, field)
    power = {name: (1. - values)[:, None, None] for name, values in influence.items()}
    daily_offsets = {name: (offset[field] * power[name], offset["tas"] * power[name]) for name in modes}
    shape = (len(tile.latitude), len(tile.longitude))
    zeros = np.zeros((86 * 12, shape[0] * shape[1], 2), dtype=np.float32)
    coordinates = {"time": calendar.values[dates], "lat": tile.latitude, "lon": tile.longitude}
    total = {}

    def measure(name, values, average):
        data = {field: (DIMENSIONS, values)}
        if section == LOWER:
            data["tas"] = (DIMENSIONS, average)
        indices = equivalent_annual_indices(xr.Dataset(data, coords=coordinates), history, group_years=years, columns=columns)
        contribution = indices.fillna(0).astype(np.float64).sum("realization")
        total[name] = total[name] + contribution if name in total else contribution

    members = tile.options[0].members
    for first in range(0, members, tile.batch):
        raw, mean = bank.generate(first, dates)
        if replay:
            control, average = independent_control(raw, mean, offset[field], offset["tas"], section,
                                                   zeros, blend, dates, confidence)
            measure(CURRENT, control, average)
        for name in modes:
            field_offset, mean_offset = daily_offsets[name]
            projected, average = independent_control(raw, mean, field_offset, mean_offset, section,
                                                       zeros, blend, dates, confidence)
            if name == TAIL_TRANSITION and threshold is not None:
                grouped = (len(raw), len(dates), shape[0] * shape[1])
                projected = protect_percentile(
                    raw.reshape(grouped), projected.reshape(grouped), average.reshape(grouped), threshold,
                    layout[1][dates], influence[name], section == LOWER,
                ).reshape(raw.shape)
            inconsistent = projected > average if section == LOWER else projected < average
            if inconsistent.any() or not np.isfinite(projected).all() or not np.isfinite(average).all():
                raise ValueError(f"Unphysical {section} forecast in {tile.target} at row {tile.first_row}")
            measure(name, projected, average)

    previous_columns = complete.isel(lon=np.flatnonzero(active))

    def finish(name):
        updated = (total[name] / members).astype(np.float32).transpose("time", "lat", "lon")[columns]
        if len(updated.time) != stop:
            raise ValueError("Unexpected size of the daily-model climate indices")
        np.testing.assert_array_equal(updated.time.values, previous_columns.time.values[1:stop + 1])
        combined = xr.concat((previous_columns.isel(time=[0]), updated, previous_columns.isel(time=slice(stop + 1, None))),
                             dim="time")
        return stitched(complete, combined, mask, active)

    if replay:
        expected = finish(CURRENT)
        xr.testing.assert_equal(expected, complete)
        item["exact_v15_replay"] = True
    for mode, path in paths.items():
        result = finish(mode)
        end = phases[mode].last_changed_year
        xr.testing.assert_equal(result.isel(time=slice(end + 1, None)), complete.isel(time=slice(end + 1, None)))
        write_indices(result, path)
    item.update(recomputed_years=stop, elapsed_seconds=time.monotonic() - started)
    record(receipt, item)
    return item



def compare(case, directory, configurations, modes, partial):
    config = configurations[LOWER]
    rows = config["tile_rows"]
    lat, lon, mask, _, regions = geography(config)
    if not partial and (int(mask.sum()) != 1746 or regions != 46 or config["members"] != 48):
        raise ValueError("V16 needs the same held-out footprint as V15")
    obs = tile_files(baseline_paths(case)[-1], "truth", rows)
    base = original_forecast(case, rows)
    untouched = base.drop_vars([name for group in BRANCHES.values() for name in group])
    forecasts = {CURRENT: base}
    if config["weak_warming_weight"]:
        for mode in modes:
            branches = [tile_files(directory / section, calibrated_name(section, mode), rows)
                        for section in SECTIONS]
            forecasts[mode] = xr.merge((untouched, *branches), join="exact")[list(CLIMX_INDEX_COLUMNS)]
    else:
        for section in SECTIONS:
            row = configurations[section]["exact_replay_rows"][0]
            audit = read(directory / section / f"tile-{row:03d}-{section}-check.json")
            if not audit["exact_v15_replay"]:
                raise ValueError(f"{case} {section} needs a daily replay of the carried V15 forecast")
        forecasts.update(dict.fromkeys(modes, base))

    official = read(PINNED)["folds"][case]
    scores, disagreement = {}, 0.
    for start, end in PERIODS:
        period = f"{start}-{end}"
        dates = slice(f"{start}-01-01", f"{end}-01-01")
        actual = obs.sel(time=dates)
        metrics = {}
        for model, forecast in forecasts.items():
            predicted = forecast.sel(time=dates)
            values = official_score(actual, predicted, lat, lon)
            independent = sampled_score(actual, predicted, lat, lon)
            max_abs = max(abs(values[name] - independent[name]) for name in values)
            disagreement = max(disagreement, max_abs)
            metrics[model] = values
        if period in official and not partial:
            known = official[period][PROTECTED]
            np.testing.assert_allclose([metrics[CURRENT][name] for name in known], list(known.values()), atol=1.e-8, rtol=0.)
        scores[period] = metrics
        print(case, period, {mode: {code: round(values[code] - metrics[CURRENT][code], 9)
              for code in ("nNSE", "CSDI", "TXx", "FD", "GSL", "SU", "ID")}
              for mode, values in metrics.items()}, flush=True)
    if disagreement > 1.e-8:
        raise ValueError(f"Official and independently implemented scores disagree by {disagreement}")
    return {"scores": scores, "land_cells": int(mask.sum()), "regions": regions, "maximum_score_disagreement": disagreement}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("validate", *TRAIN_SCENARIOS, TEST_SCENARIO))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sections", choices=SECTIONS, nargs="+", default=SECTIONS)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--replay-rows", type=int, nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--index-years", type=int, default=85)
    parser.add_argument("--full-horizon", action="store_true")
    parser.add_argument("--reference-daylight", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.index_years < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("Use positive worker and index periods and distinct modes")
    if args.case != TEST_SCENARIO and tuple(args.sections) != SECTIONS:
        parser.error("Paired scoring requires both temperature branches")
    cases = TRAIN_SCENARIOS if args.case == "validate" else (args.case,)
    directories, work, configurations = {}, [], {}
    for case in cases:
        path = (args.out / case).resolve() if args.case == "validate" else args.out.resolve()
        directories[case] = path
        configurations[case] = {}
        for section in args.sections:
            destination = path / section
            destination.mkdir(parents=True, exist_ok=True)
            jobs, config, bias, phases = setup(case, destination, args, section)
            configured = set(args.replay_rows)
            if case != TEST_SCENARIO and not config["weak_warming_weight"]:
                replay_job = next((job for job in jobs if job.core.first_row == 18), jobs[0])
                configured = {replay_job.core.first_row}
                config = {**config, "exact_replay_rows": sorted(configured)}
                jobs = [replay_job]
            configurations[case][section] = config
            for job in jobs:
                modes = tuple(args.modes) if config["weak_warming_weight"] else tuple(args.modes[:1])
                work.append((job, section, modes, phases, bias, args.index_years, job.core.first_row in configured,
                             args.full_horizon, not args.reference_daylight, config["weak_warming_weight"]))

    start = time.monotonic()
    workers = safe_workers(args.workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(branch, *job) for job in work]
        for count, future in enumerate(as_completed(futures), 1):
            print(f"{count}/{len(futures)}", future.result(), flush=True)

    backtests = {case: compare(case, directories[case], configurations[case], tuple(args.modes), args.rows is not None)
                 for case in cases if case != TEST_SCENARIO}
    record(args.out / "run.json", {"configuration": configurations, "folds": backtests,
                                  "workers": workers, "elapsed_seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
