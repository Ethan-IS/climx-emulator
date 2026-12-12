"""Rebuild all daily ClimX fields using the V18 policy with a variable ensemble size."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
V18 = WORK / "improvement-v18"
sys.path.insert(0, str(V18))
from run_rain import INPUT, fit_region_gate, inherited as rain_generator, initialize, region_grid
from v18_reference import (
    ARCHIVE, CLIMX_INDEX_COLUMNS, LOWER, OUTPUT, RAIN, TEST_SCENARIO, THERMAL, TRAIN_SCENARIOS, UPPER,
    baseline_paths, control, digest, geography, official_score, read, record, sampled_score, tile_files,
)
from run_joint import (
    DIMENSIONS, FINAL, MonthBlend, Months, calendar_layout, equivalent_annual_indices, fit_locations,
    history_for, indices_xclim, inherited, projected_calendar, supported_years, temperature_response, write_indices,
)
from run_temperature import matched_jobs, rnNSE
from run_v4 import LAT, LON, VARIABLES, weather_batch
from model_v3 import DailyTileModel, daily_arrays, estimate_tile_moments, plan_members
from day_thresholds_v15 import low_warming_weight
from initial_baseline import fitting_first_year
from seasonal_transition import fit, SLOW_TRANSITION
from seasonal_bias_native import SOURCE

V18_OUT = OUTPUT / "ClimX-V18"
POLICY = read(V18_OUT / "V18-paired-validation.json")["selected"]["thermal"]
TEMPERATURE = ("tasmin", "tas", "tasmax")
ANCILLARY = ("huss", "psl", "sfcWind")
FORECAST = "indices"
DATES = np.arange(2015, 2101)


@dataclass(frozen=True)
class Inputs:
    gates: np.ndarray
    seasonal_bias: Path
    response_weight: np.ndarray
    partition: int
    ancillary: bool
    fingerprint: str


def hashes():
    files = [Path(module.__file__).resolve() for module in list(sys.modules.values())
             if getattr(module, "__file__", None)]
    # Freeze only the imported model and scoring code, independent of worker imports.
    return {str(path.relative_to(WORK)): digest(path) for path in sorted(set(files))
            if path.suffix == ".py" and path.is_relative_to(WORK)
            and path.relative_to(WORK).parts[0].startswith(("improvement", "upstream"))
            and path.name != "package_v19.py"}


def settings(case, folder, count, partition, auxiliary):
    folder.mkdir(parents=True, exist_ok=True)
    jobs, earlier = matched_jobs(case, folder)
    exemplar = jobs[0].core
    trained = exemplar.training
    if (set(trained) != set(TRAIN_SCENARIOS) - {case} or case in trained
            or exemplar.state.holdout_observed is not None):
        raise ValueError("The target scenario must be absent from training and calibration")
    native = case == TEST_SCENARIO
    policy_root = V18 / ("joint-native" if native else "joint-support-validation")
    previous = read(policy_root / case / "v18-configuration.json")
    for name in ("train", "release", "tile_size", "tile_rows", "latitude_indices", "longitude_indices", "batch"):
        if earlier[name] != previous[name]:
            raise ValueError(f"Changed forecast geometry or split for {case}: {name}")
    for filename, stamp in previous["v18_sources"].items():
        if stamp != digest(V18 / filename):
            raise ValueError(f"V18 source changed: {filename}")
    if native:
        bias = WORK / "improvement-v15" / "native-seasonal-bias" / previous["stationary_bias"]["filename"]
    else:
        bias = SOURCE / case / f"{case}-monthly-curvature.npz"
    if digest(bias) != previous["stationary_bias"]["sha256"] or previous["stationary_bias"]["training"] != list(trained):
        raise ValueError("Unverified training-only seasonal offset")
    option = replace(exemplar.options[0], members=count)
    plan = plan_members(exemplar.state, trained, option)
    if len(plan.entries) != count or len(set(plan.entries)) != count or any(k not in trained for k, _ in plan.entries):
        raise ValueError("Distinct permitted daily source years are required")
    np.testing.assert_array_equal(
        np.sort(plan.assignments, axis=1), np.broadcast_to(np.arange(count), (len(DATES), count))
    )
    jobs = [replace(job, core=replace(job.core, options=(option,), plans={option.name: plan})) for job in jobs]
    support = supported_years(exemplar)
    coverage = float(support[1:-1].mean())
    if not native:
        np.testing.assert_allclose(coverage, POLICY["support_by_holdout"][case], atol=1e-7, rtol=0)
    enabled = coverage >= POLICY["minimum_support"]
    weights = support if enabled else np.zeros_like(support)
    manifest = {
        "target": case, "train": list(trained), "release": earlier["release"],
        "latitude": earlier["latitude_indices"], "longitude": earlier["longitude_indices"],
        "rows": earlier["tile_rows"], "tile_size": earlier["tile_size"], "batch": earlier["batch"],
        "count": count, "assignment": plan.assignments.tolist(),
        "donors": [[key, int(year)] for key, year in plan.entries],
        "counts": dict(Counter(key for key, _ in plan.entries)),
        "source_manifests": {key: digest(exemplar.root / key / "manifest.json") for key in trained},
        "initial_conditions": {key: digest(INPUT / f"{key}-2015.npy") for key in trained},
        "forecast_state": exemplar.state.projected.tolist(), "seasonal_bias": digest(bias),
        "response_support": coverage, "use_location": enabled, "policy": POLICY,
        "v18_training_configuration": digest(policy_root / case / "v18-configuration.json"),
        "daily_fields": list(VARIABLES) if auxiliary else [*TEMPERATURE, "pr"],
        "aggregation": "unweighted realization mean of official daily-field indices",
        "partition": partition, "sources": hashes(),
    }
    path = folder / "configuration.json"
    if path.is_file() and read(path) != manifest:
        raise ValueError(f"Refusing to reuse checkpoints with changed inputs in {folder}")
    if not path.is_file():
        record(path, manifest)
    gates = fit_region_gate(trained, INPUT)
    return jobs, Inputs(gates, bias, weights, partition, auxiliary, digest(path))


def annual(weather, coordinates, historical, names, partition):
    if not all(np.isfinite(values).all() for values in weather.values()):
        raise ArithmeticError("Invalid weather prior to daily index calculation")
    ds = xr.Dataset({field: (DIMENSIONS, values) for field, values in weather.items()}, coords=coordinates)
    result = equivalent_annual_indices(ds, historical, group_years=partition, columns=names)
    # Follow the starter writer convention for undefined periods in individual members.
    return result.fillna(0).astype(np.float64).sum("realization").transpose("time", "lat", "lon")


def rain_and_initial(job, inputs, layout, months, blend, coords, history):
    tile = job.core
    members = tile.options[0].members
    rows, cols = tile.latitude_slots, tile.longitude_slots
    regions = region_grid()[0][rows[:, None], cols]
    bank = {case: np.load(INPUT / f"{case}-2015.npy", mmap_mode="r")[:, :, rows[:, None], cols]
            for case in tile.training}
    # Use the original uncut geometry to reconstruct the first-year temperature state.
    # All rain, including 2015, comes from the freshly fitted ensemble below.
    dates = fitting_first_year(job, layout, months)
    generator = rain_generator(job, layout, months, blend)
    total, initial = None, {}
    for first in range(0, members, tile.batch):
        rain = generator(first)
        start = dates.pop(first)
        start["pr"] = rain[:, :365]
        fields = initialize(start, first, bank, inputs.gates, regions, members)
        rain[:, :365] = fields.pop("pr")
        initial[first] = fields
        if rain.min() < 0 or len(rain) != tile.batch:
            raise ArithmeticError("Invalid rainfall or member count")
        values = annual({"pr": rain}, coords, history, RAIN, inputs.partition)
        total = values if total is None else total + values
    return (total / members).astype(np.float32), initial


def thermal_indices(job, inputs, layout, months, blend, coords, history, initial):
    tile = job.core
    phase = fit(tile, low_warming_weight(tile), SLOW_TRANSITION)
    dates = np.arange(365, len(layout[0]))
    low = inherited(job, LOWER, phase, inputs.seasonal_bias, layout, months, blend, dates)
    high = inherited(job, UPPER, phase, inputs.seasonal_bias, layout, months, blend, dates)
    corrections = {}
    if inputs.response_weight.any():
        models = dict(zip(TEMPERATURE, POLICY["daily_temperature_modes"], strict=True))
        shifts = fit_locations(tile, models, temperature_response(tile), {LOWER: low, UPPER: high}, blend, dates)
        scale = inputs.response_weight[layout[0][dates], None, None]
        corrections = {key: offset * scale for key, offset in shifts.items()}
        del shifts
    members = tile.options[0].members
    total = None
    for first in range(0, members, tile.batch):
        minimum, average = low(first)
        maximum, other = high(first)
        np.testing.assert_array_equal(average, other)
        del other
        future = {"tasmin": minimum, "tas": average, "tasmax": maximum}
        for field, amount in corrections.items():
            future[field] = future[field] + amount
        np.minimum(future["tasmin"], future["tas"], out=future["tasmin"])
        np.maximum(future["tasmax"], future["tas"], out=future["tasmax"])
        start = initial.pop(first)
        fields = {key: np.concatenate((start[key], future[key]), axis=1) for key in TEMPERATURE}
        if ((fields["tasmin"] > fields["tas"]).any() or (fields["tas"] > fields["tasmax"]).any()
                or len(fields["tas"]) != tile.batch):
            raise ArithmeticError("Daily temperature ordering or member count failed")
        values = annual(fields, coords, history, THERMAL, inputs.partition)
        total = values if total is None else total + values
        del minimum, average, maximum, fields, future
    return (total / members).astype(np.float32)


def ancillary_fields(job, layout, months):
    """Stream the remaining three daily fields using the same member assignments."""
    tile = job.core
    option = tile.options[0]
    plan = tile.plans[option.name]
    grid = tile.latitude_slots, tile.longitude_slots
    moments = estimate_tile_moments(tile.root, tile.training, tile.state, *grid, ancillary_training=tile.training)
    bank = {name: daily_arrays(tile.root, plan, name, *grid) for name in ANCILLARY}
    model = DailyTileModel(moments, bank, None, None)
    limits = {}
    for first in range(0, option.members, tile.batch):
        daily = weather_batch(tile, model, layout, first, ANCILLARY, ancillary=False, monthly=months)
        for key, values in daily.items():
            if values.shape[:2] != (tile.batch, len(layout[0])) or not np.isfinite(values).all():
                raise ArithmeticError(f"Invalid auxiliary field {key}")
            before = limits.get(key, (float("inf"), -float("inf")))
            limits[key] = [min(before[0], float(values.min())), max(before[1], float(values.max()))]
        del daily
    return limits


def run_tile(job, inputs):
    tile = job.core
    row = tile.first_row
    stem = f"tile-{row:03d}"
    dest = tile.output / f"{stem}-{FORECAST}.nc"
    marker = tile.output / f"{stem}-complete.json"
    if marker.is_file() and dest.is_file():
        check = read(marker)
        if check["config"] == inputs.fingerprint and check["sha256"] == digest(dest):
            return check
    began = time.monotonic()
    label = f"{tile.target}/{tile.options[0].members}/{row}"
    indices_xclim._PERCENTILE_CACHE.clear()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    coords = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    history = history_for(tile)
    rain, initial = rain_and_initial(job, inputs, layout, months, blend, coords, history)
    elapsed_rain = time.monotonic() - began
    print(label, "rain and initialization", round(elapsed_rain, 1), flush=True)
    thermal = thermal_indices(job, inputs, layout, months, blend, coords, history, initial)
    elapsed_thermal = time.monotonic() - began - elapsed_rain
    print(label, "temperature", round(elapsed_thermal, 1), flush=True)
    ancillary = ancillary_fields(job, layout, months) if inputs.ancillary else {}
    data = xr.merge((thermal, rain), join="exact")[list(CLIMX_INDEX_COLUMNS)]
    np.testing.assert_array_equal(data.time.dt.year.values, DATES)
    if not np.isfinite(data.to_array().values).all():
        raise ArithmeticError("Non-finite aggregated score data")
    write_indices(data, dest)
    receipt = {"case": tile.target, "row": row, "members": tile.options[0].members, "config": inputs.fingerprint,
               "sha256": digest(dest), "rain_and_init_seconds": elapsed_rain, "temperature_seconds": elapsed_thermal,
               "auxiliary_ranges": ancillary, "cells": len(tile.latitude) * len(tile.longitude),
               "seconds": time.monotonic() - began, "official_daily_indices": True}
    record(marker, receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("validate", TEST_SCENARIO, *TRAIN_SCENARIOS))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--counts", type=int, nargs="+", choices=(48,64,96), default=[96])
    p.add_argument("--rows", type=int, nargs="+")
    p.add_argument("--partition", type=int, default=85)
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    started = time.monotonic()
    cases = TRAIN_SCENARIOS if args.case == "validate" else (args.case,)
    work = []
    for case in cases:
        for count in args.counts:
            folder = (args.out / case / str(count)).resolve()
            jobs, fit_data = settings(case, folder, count, args.partition, case == TEST_SCENARIO)
            selected = [j for j in jobs if args.rows is None or j.core.first_row in args.rows]
            if args.rows is not None and len(selected) != len(set(args.rows)):
                p.error("Unknown tile requested")
            work.extend((job, fit_data) for job in selected)
    work.sort(key=lambda pair: (pair[0].core.first_row != 130, pair[0].core.first_row != 18,
                                pair[0].core.first_row))
    workers = min(args.workers, len(work))
    print("start", len(work), "tiles", workers, "workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        tasks = [executor.submit(run_tile, job, data) for job,data in work]
        for i, task in enumerate(as_completed(tasks), 1):
            try:
                entry = task.result()
            except BaseException:
                for queued in tasks:
                    queued.cancel()
                raise
            print(f"done {i}/{len(tasks)}", entry["case"], entry["members"], entry["row"],
                  round(entry["seconds"], 1), flush=True)
    print("finished", round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    main()
