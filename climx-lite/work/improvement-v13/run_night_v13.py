"""Train, validate and run the native nighttime-temperature V13 emulator."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from run_quantile import HERE, OLD_RAIN, V12, baseline, digest, record
from night_cold_archive import CACHE as COLD_CACHE
from night_cold_fit import MODES as COLD_MODES, observed_minimum, refit, simulated_minimum
from night_replay import replay
from night_targets import CACHE, MEAN, MODES as BASE_MODES, WITH_EXTREMES, expected_nights, fit_residual, generate, weather_moments
from prepare_v7 import region_grid
from regional_temperature import ANCHORS, ANCHOR_DAYS, START_MONTHS
from run_temperature import rnNSE, sampled_score
from run_v11 import (
    CLIMX_INDEX_COLUMNS, DIMENSIONS, Months, TEST_SCENARIO, TRAIN_SCENARIOS, baseline_paths, calendar_layout,
    checked_inputs, equivalent_annual_indices, history_for, indices_xclim, projected_calendar,
    read, safe_workers, tile_files, write_indices,
)
from temperature_check import MonthBlend
from weather_statistics import BASE, HISTORY

COLUMNS = ("FD", "TR", "TNn", "CSDI")
REQUESTED = COLUMNS[:3]
PERIODS = ((2015, 2100), (2015, 2099))
MODES = (*BASE_MODES, *COLD_MODES)
CODE = ("night_targets.py", "night_replay.py", "night_cold_archive.py", "night_cold_fit.py", "run_night_v13.py")
CONTROL_SCORE = "v12"


def matching(case, output, rows, methods, partition, replay_rows):
    jobs, config = checked_inputs(case, output, rows)
    base = V12 / ("native-v12/run.json" if case == TEST_SCENARIO else "paired-validation.json")
    archive = read(base)["configuration"]
    old = archive if case == TEST_SCENARIO else archive[case]
    identical = ("target", "train", "release", "donor_sources", "members", "batch", "daily_projection",
                 "latitude_indices", "longitude_indices")
    if any(config[key] != old[key] for key in identical) or not set(config["tile_rows"]).issubset(old["tile_rows"]):
        raise ValueError("The validation or forecast is not paired with V12")
    sources = {key: read(CACHE / key / "source.json") for key in (HISTORY, *config["train"])}
    if case in sources or any(entry["release"] != config["release"] for entry in sources.values()):
        raise ValueError("The temperature calibration sources differ from the organizer split")
    cold = {key: read(COLD_CACHE / key / "source.json") for key in (HISTORY, *config["train"])}
    if case in cold or any(entry["release"] != config["release"] for entry in cold.values()):
        raise ValueError("The monthly minimum-temperature archives differ from the organizer split")
    config.update(
        modes=list(methods),
        used_latitude_indices=np.concatenate([job.core.latitude_slots for job in jobs]).tolist(),
        index_years_used=partition or config["index_years"],
        exact_replay_rows=list(replay_rows),
        input_v12_sha256=digest(base),
        night_training_sources=sources,
        cold_temperature_sources=cold,
        model_sources={name: digest(HERE / name) for name in CODE},
        anchor_degrees="degC",
    )
    return jobs, config


def fit(job, layout, months, blend, methods):
    tile = job.core
    rows, cols = tile.latitude_slots, tile.longitude_slots
    zones = region_grid()[0][rows[:, None], cols]
    goal = expected_nights(tile, zones)
    existing = replay(job, layout, months, blend, zones)
    training = np.zeros_like(goal.expected, dtype=np.float64)
    derivatives = np.zeros((*training.shape, 4), dtype=np.float64)
    cold_modes = tuple(name for name in methods if name in COLD_MODES)
    lowest = np.zeros(training.shape[:-1], dtype=np.float64) if cold_modes else None
    members = tile.options[0].members
    for first in range(0, members, tile.batch):
        simulated = existing(first, ANCHOR_DAYS)["tasmin"]
        current, jacobian = weather_moments(simulated, goal)
        training += current
        derivatives += jacobian
        if lowest is not None:
            lowest += simulated_minimum(simulated)
    base = tuple(dict.fromkeys((*methods, WITH_EXTREMES))) if cold_modes else methods
    coefficients, pivot = fit_residual(tile, goal, training / members, derivatives / members, base)
    if cold_modes:
        cold_expected = observed_minimum(tile, zones, goal)
        coefficients.update(refit(tile, goal, coefficients, cold_expected, lowest / members, derivatives / members, cold_modes))
    simulated_mean = (training[..., MEAN] / members).reshape(len(ANCHORS), 12, len(rows), len(cols))
    return existing, {name: coefficients[name] for name in methods}, pivot, simulated_mean


def anchor_mean(values):
    focused = values[:, ANCHOR_DAYS - 365]
    totals = np.add.reduceat(focused, START_MONTHS, axis=1, dtype=np.float64).sum(axis=0, dtype=np.float64)
    count = np.diff(np.r_[START_MONTHS, focused.shape[1]])
    mean = totals / count[:, None, None] - BASE * len(values)
    return mean.reshape(len(ANCHORS), 12, *values.shape[2:])


def run_tile(job, methods, group_years, check_replay=False):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    outputs = {name: tile.output / f"{stem}-{name}.nc" for name in methods}
    summary = tile.output / f"{stem}-anchors.npz"
    receipt = tile.output / f"{stem}-check.json"
    if (receipt.is_file() and all(path.is_file() for path in outputs.values())
            and (not tile.validation or summary.is_file())):
        return read(receipt)
    started = time.monotonic()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    make_weather, coefficients, pivot, simulated = fit(job, layout, months, blend, methods)
    trained = time.monotonic() - started
    indices_xclim._PERCENTILE_CACHE.clear()
    historical = history_for(tile)[["tasmin"]]
    included = np.arange(365, len(calendar))
    coordinates = {"time": calendar.values[included], "lat": tile.latitude, "lon": tile.longitude}
    members = tile.options[0].members
    totals = {}
    means = {name: np.zeros_like(simulated) for name in methods}

    def accumulate(name, values):
        dataset = xr.Dataset({"tasmin": (DIMENSIONS, values)}, coords=coordinates)
        annual = equivalent_annual_indices(dataset, historical, group_years=group_years, columns=COLUMNS)
        over_members = annual.fillna(0).astype(np.float64).sum("realization")
        totals[name] = totals[name] + over_members if name in totals else over_members

    for first in range(0, members, tile.batch):
        fields = make_weather(first, included)
        if check_replay:
            accumulate(CONTROL_SCORE, fields["tasmin"])
        for name in methods:
            prediction = generate(fields, coefficients[name], pivot, blend, included)
            if not np.isfinite(prediction).all() or np.any(prediction > fields["tas"]):
                raise ValueError(f"Invalid daily minimum temperature for {name} {tile.target} {tile.first_row}")
            if tile.validation:
                means[name] += anchor_mean(prediction)
            accumulate(name, prediction)

    original = baseline(tile.target, [tile.first_row])[list(COLUMNS)]
    if check_replay:
        previous = (totals.pop(CONTROL_SCORE) / members).astype(np.float32).transpose("time", "lat", "lon")
        xr.testing.assert_equal(previous, original.isel(time=slice(1, None)))
    for name, path in outputs.items():
        projection = (totals[name] / members).astype(np.float32)
        result = xr.concat([original.isel(time=[0]), projection], dim="time").transpose("time", "lat", "lon")
        write_indices(result[list(COLUMNS)], path)
    if tile.validation:
        temporary = summary.with_suffix(".part.npz")
        np.savez_compressed(temporary, **{name: value / members for name, value in means.items()}, v12=simulated)
        temporary.replace(summary)
    item = {"target": tile.target, "training": list(tile.training), "row": tile.first_row, "members": members,
            "exact_v12_replay": check_replay, "fit_seconds": trained, "seconds": time.monotonic() - started,
            "index_years_used": group_years, "mean_abs_daily_correction_parameters": {
                name: np.mean(np.abs(values), axis=(0, 1, 2)).tolist() for name, values in coefficients.items()}}
    record(receipt, item)
    return item


def geography(config):
    rows, columns = (np.asarray(config[name]) for name in ("used_latitude_indices", "longitude_indices"))
    mask, lat = rnNSE._decode_mask()
    selected = mask[rows[:, None], columns]
    area = np.broadcast_to(np.cos(np.deg2rad(lat[rows]))[:, None], selected.shape)
    land = selected >= 0
    zones, region = np.unique(selected[land], return_inverse=True)
    weights = area[land] / np.bincount(region, weights=area[land])[region] / len(zones)
    return rows, columns, land, weights, len(zones)


def physical_error(config, case, folder, modes, rows, columns, land, weights):
    if len(config["tile_rows"]) != 8:
        return {}
    raw = np.load(CACHE / case / "local.npy", mmap_mode="r")
    truth = np.stack([raw[year, ..., MEAN][:, rows[:, None], columns][..., land] for year in ANCHORS])
    time_scale = (ANCHORS - ANCHORS.mean()) / 10.
    reports = {}
    for name in (CONTROL_SCORE, *modes):
        chunks = []
        for row in config["tile_rows"]:
            with np.load(folder / f"tile-{row:03d}-anchors.npz", allow_pickle=False) as data:
                chunks.append(data[name])
        modeled = np.concatenate(chunks, axis=2)[..., land]
        if config.get("anchor_degrees") != "degC" and name != CONTROL_SCORE:
            modeled -= BASE
        error = modeled - truth
        bias = np.square(error.mean(axis=0))
        slope = np.einsum("y,ymp->mp", time_scale, error, optimize=False) / np.sum(time_scale ** 2)
        climate_rmse = np.sqrt(np.sum(bias * weights, axis=-1).mean())
        trend_rmse = np.sqrt(np.sum(np.square(slope) * weights, axis=-1).mean())
        reports[name] = {"climatology_rmse_kelvin": float(climate_rmse), "warming_rmse_kelvin_per_decade": float(trend_rmse)}
    return reports


def compare(case, config, folder, methods, partial):
    starts = config["tile_rows"]
    latitude, longitude, land, weights, regions = geography(config)
    grid = (latitude, longitude)
    reference = baseline(case, starts)
    truth = tile_files(baseline_paths(case)[-1], "truth", starts)
    models = {CONTROL_SCORE: reference}
    for name in methods:
        new = tile_files(folder, name, starts)
        xr.testing.assert_equal(new.isel(time=[0]), reference[list(COLUMNS)].isel(time=[0]))
        models[name] = xr.merge([reference.drop_vars(list(COLUMNS)), new], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    if not partial:
        previous = read(V12 / "paired-validation.json")["scores"][case][OLD_RAIN]
        replicated = sampled_score(truth, reference, *grid)
        np.testing.assert_allclose([replicated[name] for name in CLIMX_INDEX_COLUMNS],
                                   [previous[name] for name in CLIMX_INDEX_COLUMNS], rtol=0., atol=1.e-8)
        if not (land.sum() == 1746 and regions == 46):
            raise ValueError("The V12 validation geography has changed")
    result, error = {}, {}
    for start, end in PERIODS:
        period = f"{start}-{end}"
        date = slice(f"{start}-01-01", f"{end}-01-01")
        observed = truth.sel(time=date)
        result[period], error[period] = {}, {}
        for name, view in models.items():
            predicted = view.sel(time=date)
            result[period][name] = sampled_score(observed, predicted, *grid)
            error[period][name] = {
                metric: float(np.sum(np.abs(predicted[metric].values - observed[metric].values)[:, land]
                                     .mean(axis=0) * weights)) for metric in REQUESTED
            }
        print(case, period, {name: {metric: points[metric] for metric in (*REQUESTED, "nNSE")}
                            for name, points in result[period].items()}, flush=True)
    physical = physical_error(config, case, folder, methods, latitude, longitude, land, weights)
    return {"scores": result, "mean_absolute_error": error, "monthly_daily_minimum_temperature": physical,
            "land_cells": int(land.sum()), "regions": regions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO, "validate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(BASE_MODES))
    parser.add_argument("--index-years", type=int)
    parser.add_argument("--replay-rows", type=int, nargs="*", default=[])
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("Use positive workers and distinct modes")
    cases = TRAIN_SCENARIOS if args.case == "validate" else (args.case,)
    folders, settings, jobs = {}, {}, {}
    for case in cases:
        output = (args.out / case if args.case == "validate" else args.out).resolve()
        output.mkdir(parents=True, exist_ok=True)
        tasks, config = matching(case, output, args.rows, args.modes, args.index_years, args.replay_rows)
        manifest = output / "configuration.json"
        if manifest.is_file() and read(manifest) != config:
            raise ValueError("Previous results belong to a different nighttime experiment")
        record(manifest, config)
        folders[case], settings[case], jobs[case] = output, config, tasks
    began = time.monotonic()
    dispatch = [item for group in zip(*jobs.values(), strict=True) for item in group]
    workers = safe_workers(args.workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(run_tile, job, tuple(args.modes), settings[job.core.target]["index_years_used"],
                               job.core.first_row in args.replay_rows) for job in dispatch]
        for number, done in enumerate(as_completed(pending), 1):
            print(f"{number}/{len(dispatch)}", done.result(), flush=True)
    scores = {case: compare(case, settings[case], folders[case], args.modes, args.rows is not None)
              for case in cases if case != TEST_SCENARIO}
    record(args.out / "run.json", {"configuration": settings, "folds": scores, "workers": workers,
                                  "elapsed_seconds": time.monotonic() - began})


if __name__ == "__main__":
    main()
