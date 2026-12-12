"""Train and validate a new nocturnal temperature distribution on matched ClimX folds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import xarray as xr
from numba import njit

HERE = Path(__file__).resolve().parent
V16 = HERE.parent / "improvement-v16"
sys.path.insert(0, str(V16))
from run_v16 import (
    CLIMX_INDEX_COLUMNS,
    DIMENSIONS,
    LOWER,
    SECTIONS,
    TEST_SCENARIO,
    TRAIN_SCENARIOS,
    UPPER,
    MonthBlend,
    Months,
    area_subset,
    baseline_paths,
    calendar_layout,
    calibrated_name,
    digest,
    equivalent_annual_indices,
    geography,
    history_for,
    indices_xclim,
    original_forecast,
    previous,
    official_score,
    projected_calendar,
    read,
    record,
    safe_workers,
    sampled_score,
    seasonal_offsets,
    setup,
    stitched,
    tile_files,
    write_indices,
    v14_bank,
)
from day_thresholds_v15 import low_warming_weight
from night_evolution import COMBINED
from night_freeze import FROST, blend_freezing
from night_pathway import SHAPE
from night_distribution import (
    AEROSOL,
    AEROSOLS,
    FIELD,
    FREEZE,
    MODES,
    WARM,
    apply,
    learn,
    measured,
    metadata_path,
    refit,
)
from prepare_v7 import region_grid
from regional_temperature import ANCHOR_DAYS
from seasonal_transition import SLOW_TRANSITION
from weather_quantiles import HISTORY

BASELINE = "v16"
COLUMNS = ("FD", "TR", "TNn", "CSDI")
PERIODS = ((2015, 2100), (2015, 2099), (2015, 2057), (2058, 2099))
V16_VALIDATION = V16 / "validation"
V16_NATIVE = V16 / "native"
V16_OUTPUT = HERE.parents[2] / "outputs" / "ClimX-V16"
SOURCES = ("night_distribution.py", "night_pathway.py", "night_evolution.py", "night_freeze.py", "run_v17.py")
MODES = (*MODES, FROST)


def v16_fields(case, section, rows):
    production = case == TEST_SCENARIO
    root = V16_NATIVE if production else V16_VALIDATION / case
    conf = read(root / section / "v16-configuration.json")
    if not conf["weak_warming_weight"]:
        return previous(case, section, rows)
    return tile_files(root / section, calibrated_name(section, SLOW_TRANSITION), rows)


def v16_forecast(case, rows):
    control = original_forecast(case, rows)
    branches = [v16_fields(case, section, rows) for section in SECTIONS]
    unchanged = control.drop_vars([name for fields in branches for name in fields])
    return xr.merge((unchanged, *branches), join="exact")[list(CLIMX_INDEX_COLUMNS)]


def source_stamps(tile, modes):
    sources = {}
    for case in (*tile.training, HISTORY):
        source = metadata_path(tile, case)
        metadata = read(source)
        if metadata["case"] != case or metadata["field"] != FIELD:
            raise ValueError(f"Unexpected training distribution for {case}")
        sources[case] = digest(source)
    if AEROSOL in modes:
        for case in (*tile.training, tile.target):
            source = AEROSOLS / case / "configuration.json"
            details = read(source)
            if details["scenario"] != case:
                raise ValueError(f"Unexpected aerosol forcing for {case}")
            sources[f"forcing-{case}"] = digest(source)
    return sources


def configured(case, out, args):
    defaults = argparse.Namespace(
        rows=args.rows,
        index_years=args.index_years,
        replay_rows=args.replay_rows,
        modes=(SLOW_TRANSITION,),
        full_horizon=False,
        reference_daylight=False,
    )
    jobs, v16, bias, phases = setup(case, out, defaults, LOWER)
    ref = (V16_NATIVE if case == TEST_SCENARIO else V16_VALIDATION / case) / LOWER / "v16-configuration.json"
    prior = read(ref)
    equivalent = (
        "train",
        "members",
        "batch",
        "model_sources",
        "v15_sources",
        "sources_v16",
        "release",
        "stationary_bias",
        "spatial_support",
        "longitude_indices",
        "weak_warming_weight",
    )
    if (
        any(v16[key] != prior[key] for key in equivalent)
        or v16["temperature_transition"][SLOW_TRANSITION] != prior["temperature_transition"][SLOW_TRANSITION]
        or not set(v16["tile_rows"]).issubset(prior["tile_rows"])
    ):
        raise ValueError(f"{case} does not use the same V16 realization settings")
    training = source_stamps(jobs[0].core, args.modes)
    config = {
        **v16,
        "sources_v17": {name: digest(HERE / name) for name in SOURCES},
        "prior_v16_sha256": digest(ref),
        "validation_v16_sha256": digest(V16_VALIDATION / "run.json"),
        "training_distribution_sources": training,
        "v17_modes": list(args.modes),
        "official_daily_indices": args.official,
    }
    stamp = out / "v17-configuration.json"
    if stamp.is_file() and read(stamp) != config:
        raise ValueError(f"The existing run at {out} uses different settings")
    record(stamp, config)
    return jobs, config, bias, phases[SLOW_TRANSITION]


@njit(cache=True)
def screening_indices(temperature, threshold):
    """Compute the four daily-temperature indices for screening, verified against the official functions."""
    n_members, days, cells = temperature.shape
    years = (days + 364) // 365
    totals = np.zeros((years, cells, 4), dtype=np.float64)
    for member in range(n_members):
        for year in range(years):
            start = year * 365
            end = min(start + 365, days)
            coldest = np.full(cells, 500.0, dtype=np.float32)
            spell = np.zeros(cells, dtype=np.int32)
            for date in range(start, end):
                phase = date - start
                for cell in range(cells):
                    value = temperature[member, date, cell]
                    coldest[cell] = min(coldest[cell], value)
                    totals[year, cell, 0] += value < FREEZE
                    totals[year, cell, 1] += value > WARM
                    if value < threshold[phase, cell]:
                        spell[cell] += 1
                    else:
                        if spell[cell] >= 6:
                            totals[year, cell, 3] += spell[cell]
                        spell[cell] = 0
            for cell in range(cells):
                totals[year, cell, 2] += coldest[cell]
                if spell[cell] >= 6:
                    totals[year, cell, 3] += spell[cell]
    return totals


def dataset_screen(values, threshold, by_year, lat, lon):
    score = screening_indices(values.reshape(*values.shape[:2], -1), threshold)
    shaped = score.reshape(len(by_year), len(lat), len(lon), len(COLUMNS))
    return xr.Dataset(
        {name: (("time", "lat", "lon"), shaped[..., i]) for i, name in enumerate(COLUMNS)},
        coords={"time": by_year, "lat": lat, "lon": lon},
    )


def projection(job, modes, bias, phase, group_years, replay, official):
    uncut = job.core
    stem = f"tile-{uncut.first_row:03d}"
    paths = {name: uncut.output / f"{stem}-{name}.nc" for name in modes}
    note = uncut.output / f"{stem}-check.json"
    if note.is_file() and all(path.is_file() for path in paths.values()):
        return read(note)
    started = time.monotonic()
    base = v16_fields(uncut.target, LOWER, [uncut.first_row])[list(COLUMNS)]
    job, mask, enabled = area_subset(job)
    tile = job.core
    members = tile.options[0].members
    receipt = {
        "scenario": tile.target,
        "row": tile.first_row,
        "train": list(tile.training),
        "members": members,
        "active_cells": int(mask.sum()),
        "exact_v16_replay": False,
        "official_indices": official,
        "modes": list(modes),
    }
    if not enabled.any():
        for path in paths.values():
            write_indices(base, path)
        receipt["elapsed_seconds"] = time.monotonic() - started
        record(note, receipt)
        return receipt

    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    bank = v14_bank(job, FIELD, layout, months, blend)
    indices_xclim._PERCENTILE_CACHE.clear()
    historical = history_for(tile)[[FIELD]]
    valid_dates = np.arange(365, len(calendar))
    metrics_dates = base.time.values[1:]
    coordinates = {"time": calendar.values[valid_dates], "lat": tile.latitude, "lon": tile.longitude}

    def offsets(dates):
        fixed = seasonal_offsets(tile, bias, blend, dates, FIELD)
        alpha = (1.0 - phase.for_day(layout[0][dates]))[:, None, None]
        return fixed[FIELD] * alpha, fixed["tas"] * alpha

    anchor_offsets = offsets(ANCHOR_DAYS)
    daily_offsets = offsets(valid_dates)

    def inherited(first, dates, modifications):
        source, mean = bank.generate(first, dates)
        average = mean + modifications[1]
        return np.minimum(source + modifications[0], average), average

    anchor_weather = []
    for first in range(0, members, tile.batch):
        temperatures, _ = inherited(first, ANCHOR_DAYS, anchor_offsets)
        anchor_weather.append(temperatures)
    temperatures = np.concatenate(anchor_weather, axis=0)
    anchor_weather.clear()
    current, counts = measured(temperatures)
    del temperatures
    zones = region_grid()[0][tile.latitude_slots[:, None], tile.longitude_slots]
    calibrated = tuple(name for name in modes if name != FROST)
    if FROST in modes:
        calibrated = tuple(dict.fromkeys((*calibrated, COMBINED, SHAPE)))
    targets = learn(tile, zones, calibrated)
    fitted = refit(tile, targets, current, counts, bank.goals, calibrated)
    confidence = 1.0 - low_warming_weight(tile) if FROST in modes else 0.0
    receipt["fit_seconds"] = time.monotonic() - started
    threshold = None
    if not official:
        percentile = indices_xclim._percentile_threshold(
            FIELD, 10.0, historical, indices_xclim.DEFAULT_BASE_PERIOD
        )
        threshold = np.ascontiguousarray(
            percentile.transpose("dayofyear", "lat", "lon").values.reshape(365, -1)
        )
    totals = {}

    def calculate(values):
        table = xr.Dataset({FIELD: (DIMENSIONS, values)}, coords=coordinates)
        return (
            equivalent_annual_indices(table, historical, group_years=group_years, columns=COLUMNS)
            .fillna(0)
            .astype(np.float64)
            .sum("realization")[list(COLUMNS)]
        )

    def append(name, values, official_reference=False):
        if official or official_reference:
            subtotal = calculate(values)
        else:
            subtotal = dataset_screen(values, threshold, metrics_dates, tile.latitude, tile.longitude)
        totals[name] = totals[name] + subtotal if name in totals else subtotal

    checked_screen = False
    for first in range(0, members, tile.batch):
        source, average = inherited(first, valid_dates, daily_offsets)
        if replay:
            append(BASELINE, source, official_reference=True)
            if not official:
                append("screen-control", source)
        adjusted = {}
        if FROST in modes:
            adjusted[COMBINED] = apply(source, average, fitted[COMBINED], blend, valid_dates)
            spread = apply(source, average, fitted[SHAPE], blend, valid_dates) if confidence else source
            flat = (*source.shape[:2], source.shape[2] * source.shape[3])
            adjusted[FROST] = blend_freezing(
                source.reshape(flat),
                adjusted[COMBINED].reshape(flat),
                spread.reshape(flat),
                average.reshape(flat),
                confidence,
            ).reshape(source.shape)
        for name in modes:
            temperature = (
                adjusted[name]
                if name in adjusted
                else apply(source, average, fitted[name], blend, valid_dates)
            )
            if np.any(temperature > average) or not np.isfinite(temperature).all():
                raise ValueError(f"Unphysical daily minimum for {tile.target} row {tile.first_row}")
            append(name, temperature)
            if replay and first == 0 and not official:
                control = calculate(temperature).transpose("time", "lat", "lon")
                xr.testing.assert_equal(totals[name], control)
                checked_screen = True

    def finish(index):
        result = (totals[index] / members).astype(np.float32).transpose("time", "lat", "lon")[list(COLUMNS)]
        reference = base.isel(lon=np.flatnonzero(enabled))
        np.testing.assert_array_equal(result.time.values, reference.time.values[1:])
        carry = xr.concat((reference.isel(time=[0]), result), dim="time")
        return stitched(base, carry, mask, enabled)

    if replay:
        xr.testing.assert_equal(finish(BASELINE), base)
        receipt["exact_v16_replay"] = True
        if not official:
            xr.testing.assert_equal(finish("screen-control"), base)
    receipt["independent_screen_measurement"] = checked_screen
    for name, path in paths.items():
        write_indices(finish(name), path)
    receipt["elapsed_seconds"] = time.monotonic() - started
    record(note, receipt)
    return receipt


def compare(case, out, config, modes, partial):
    rows = config["tile_rows"]
    lat, lon, land, _, regions = geography(config)
    if not partial and (land.sum() != 1746 or regions != 46 or config["members"] != 48):
        raise ValueError(f"{case} does not match the V16 evaluation footprint")
    old = v16_forecast(case, rows)
    observed = tile_files(baseline_paths(case)[-1], "truth", rows)
    forecasts = {BASELINE: old}
    unaffected = old.drop_vars(list(COLUMNS))
    for name in modes:
        columns = tile_files(out, name, rows)
        xr.testing.assert_equal(columns.isel(time=[0]), old[list(COLUMNS)].isel(time=[0]))
        forecasts[name] = xr.merge((unaffected, columns), join="exact")[list(CLIMX_INDEX_COLUMNS)]
    archive = read(V16_VALIDATION / "run.json")["folds"][case]["scores"]
    outcomes = {}
    for first, end in PERIODS:
        tag = f"{first}-{end}"
        dates = slice(f"{first}-01-01", f"{end}-01-01")
        truth = observed.sel(time=dates)
        scores = {}
        for name, values in forecasts.items():
            forecast = values.sel(time=dates)
            score = official_score(truth, forecast, lat, lon)
            alternate = sampled_score(truth, forecast, lat, lon)
            if max(abs(score[key] - alternate[key]) for key in score) > 1.0e-8:
                raise ValueError("The two implementations of the nNSE metric disagree")
            scores[name] = score
        if not partial:
            pinned = archive[tag][SLOW_TRANSITION]
            np.testing.assert_allclose(
                [scores[BASELINE][name] for name in pinned], list(pinned.values()), rtol=0.0, atol=1.0e-8
            )
        print(
            case,
            tag,
            {
                name: {
                    metric: round(scores[name][metric] - scores[BASELINE][metric], 8)
                    for metric in ("nNSE", *COLUMNS)
                }
                for name in modes
            },
            flush=True,
        )
        outcomes[tag] = scores
    return {"scores": outcomes, "land_cells": int(land.sum()), "regions": regions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("validate", *TRAIN_SCENARIOS, TEST_SCENARIO))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--replay-rows", nargs="*", type=int, default=[])
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--index-years", type=int, default=85)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if args.workers < 1 or args.index_years < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("Use positive workers and index partitions and distinct models")
    if args.case == TEST_SCENARIO and not args.official:
        parser.error("The SSP2-4.5 forecast requires the official daily index calculation")
    cases = TRAIN_SCENARIOS if args.case == "validate" else (args.case,)
    settings, folders, work = {}, {}, []
    started = time.monotonic()
    for case in cases:
        folder = (args.out / case if args.case == "validate" else args.out).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        jobs, configuration, bias, phase = configured(case, folder, args)
        for item in jobs:
            work.append(
                (
                    item,
                    tuple(args.modes),
                    bias,
                    phase,
                    args.index_years,
                    item.core.first_row in args.replay_rows,
                    args.official,
                )
            )
        settings[case], folders[case] = configuration, folder
    workers = safe_workers(args.workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(projection, *item) for item in work]
        for i, done in enumerate(as_completed(pending), 1):
            print(f"{i}/{len(pending)}", done.result(), flush=True)
    results = {
        case: compare(case, folders[case], settings[case], tuple(args.modes), args.rows is not None)
        for case in cases
        if case != TEST_SCENARIO
    }
    record(
        args.out / "run.json",
        {
            "configuration": settings,
            "folds": results,
            "workers": workers,
            "elapsed_seconds": time.monotonic() - started,
        },
    )


if __name__ == "__main__":
    main()
