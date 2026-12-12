"""Test the recent-history rain prior through daily emulation and official indices."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from recent_rain import HERE, HISTORY_YEARS, history, historical_prior, history_weights, project, target_fields
from run_v11 import (
    CLIMX_INDEX_COLUMNS, DIMENSIONS, Months, RAIN, TRAIN_SCENARIOS, baseline_paths, calendar_layout,
    checked_inputs, equivalent_annual_indices, history_for, indices_xclim, projected_calendar, read, safe_workers,
    sampled_score, tile_files, write_indices, write_json,
)
from native_inputs import SAMPLE_LAT, SAMPLE_LON
from prepare_v7 import CACHE, region_grid
from calibrate_spells import Targets, adjust, fit_adjustment
from calibrate_daily import climate_fit
from rain_spells import seasons, summarize
from run_v9 import rain_baseline

NAME = "recent-history"
REFERENCE = HERE.parent / "bias-model"


def prepare(jobs, output):
    cache = output / "historical-rain.npz"
    if not cache.is_file():
        rows, cols = (axis.ravel() for axis in np.meshgrid(SAMPLE_LAT, SAMPLE_LON, indexing="ij"))
        site, regional, temperature = history(jobs[0].core, rows, cols)
        pending = cache.with_suffix(".tmp.npz")
        np.savez(pending, local=site.reshape(len(HISTORY_YEARS), 4, len(SAMPLE_LAT), len(SAMPLE_LON), -1),
                 regional=regional, climate=temperature, latitude=SAMPLE_LAT, longitude=SAMPLE_LON)
        pending.replace(cache)
    return cache


def goals(tile, cache):
    lat, lon = tile.latitude_slots, tile.longitude_slots
    locations = region_grid()[0][lat[:, None], lon]
    allowed = tile.state.training_years
    local, regional = [], []
    for case in tile.training:
        data = CACHE / case
        local.append(np.load(data / "local.npy", mmap_mode="r")[:, :, lat[:, None], lon, :][allowed])
        regional.append(np.load(data / "regional.npy", mmap_mode="r")[allowed])
    site, area = np.concatenate(local), np.concatenate(regional)
    observation = climate_fit(tile.state, tile.training)
    kernel = .78 * observation.kernel + .22 / len(site)
    site_projection, area_projection = project(kernel, site), project(kernel, area)
    site_center, area_center = site.mean(axis=0), area.mean(axis=0)
    confidence = observation.support[:, None, None, None]
    baseline = Targets(*target_fields(site_projection, area_projection, site_center, area_center, locations),
                       confidence=confidence)
    with np.load(cache) as data:
        row_index = np.searchsorted(data["latitude"], lat)
        col_index = np.searchsorted(data["longitude"], lon)
        np.testing.assert_array_equal(data["latitude"][row_index], lat)
        np.testing.assert_array_equal(data["longitude"][col_index], lon)
        hist_site = data["local"][:, :, row_index[:, None], col_index, :]
        hist_area = data["regional"]
        mixture, share = history_weights(data["climate"], tile.state.projected)
    share[0] = 0.
    earlier = historical_prior(site_projection, hist_site, mixture, share)
    pooled = historical_prior(area_projection, hist_area, mixture, share)
    enhanced = Targets(*target_fields(earlier, pooled, site_center, area_center, locations), confidence=confidence)
    return baseline, enhanced


def run_tile(job, cache, replay):
    tile = job.core
    label = f"tile-{tile.first_row:03d}"
    output, marker = (tile.output / f"{label}-{suffix}" for suffix in (f"{NAME}.nc", "check.json"))
    if marker.is_file() and output.is_file():
        return read(marker)
    started = time.monotonic()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    slots = layout[0] * 4 + seasons(layout[2])
    emulator = rain_baseline(job, layout, months)
    members = tile.options[0].members
    batches = range(0, members, tile.batch)
    summary = None
    for first in batches:
        moments = summarize(emulator(first), slots, 86 * 4)
        summary = moments if summary is None else summary + moments
    baseline, history_goal = goals(tile, cache)
    corrected = fit_adjustment(history_goal, summary, members)
    variants = {NAME: corrected}
    if replay:
        variants["v11"] = fit_adjustment(baseline, summary, members)
    del summary
    coords = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    indices_xclim._PERCENTILE_CACHE.clear()
    history_daily = history_for(tile)
    totals = {}
    for first in batches:
        raw = emulator(first)
        for mode, parameters in variants.items():
            weather = adjust(raw, slots, parameters, 1., 1.)
            if not np.isfinite(weather).all() or np.min(weather) < 0.:
                raise ValueError(f"Invalid forecast for {mode}")
            daily = xr.Dataset({"pr": (DIMENSIONS, weather)}, coords=coords)
            indices = equivalent_annual_indices(daily, history_daily, group_years=tile.index_years, columns=RAIN)
            tally = indices.fillna(0).astype(np.float64).sum("realization")
            totals[mode] = tally if first == 0 else totals[mode] + tally
    preserved = REFERENCE / f"validation-{tile.target}" / f"{label}-regional-bias-shrunk.nc"
    with xr.open_dataset(preserved) as source:
        rain = source[list(RAIN)]
        if replay:
            repeated = (totals["v11"] / members).astype(np.float32)
            xr.testing.assert_equal(repeated.isel(time=slice(1, None)), rain.isel(time=slice(1, None)))
        changed = (totals[NAME] / members).astype(np.float32)
        result = xr.concat([rain.isel(time=[0]), changed.isel(time=slice(1, None))], dim="time")
        write_indices(result.transpose("time", "lat", "lon")[list(RAIN)], output)
    item = {"row": tile.first_row, "holdout": tile.target, "training": list(tile.training),
            "exact_v11_rain_replay": replay, "seconds": time.monotonic() - started}
    write_json(marker, item)
    return item


def evaluate(case, folder, configuration):
    rows = configuration["tile_rows"]
    control = tile_files(REFERENCE / f"validation-{case}", "regional-bias-shrunk", rows)
    trial = xr.merge([control.drop_vars(list(RAIN)), tile_files(folder, NAME, rows)], join="exact")
    xr.testing.assert_equal(control.isel(time=[0]), trial.isel(time=[0]))
    truth = tile_files(baseline_paths(case)[-1], "truth", rows)
    geo = [np.asarray(configuration[key]) for key in ("used_latitude_indices", "longitude_indices")]
    base = sampled_score(truth, control, *geo)
    improved = sampled_score(truth, trial, *geo)
    archived = read(REFERENCE / "paired-validation.json")["folds"][case]["regional-bias-shrunk"]["nNSE"]
    for key in (*CLIMX_INDEX_COLUMNS, "nNSE"):
        np.testing.assert_allclose(base[key], archived[key], rtol=0., atol=3.e-10)
    delta = {key: improved[key] - base[key] for key in (*RAIN, "nNSE")}
    delta["rain_average"] = float(np.mean([delta[key] for key in RAIN]))
    print(case, delta, flush=True)
    return {"v11": base, NAME: improved, "deltas": delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configs, datasets, folds = {}, {}, {}
    for case in TRAIN_SCENARIOS:
        folder = args.out.resolve() / case
        folder.mkdir(exist_ok=True)
        jobs, config = checked_inputs(case, folder, None)
        config["used_latitude_indices"] = np.concatenate([job.core.latitude_slots for job in jobs]).tolist()
        validation = read(REFERENCE / f"validation-{case}" / "configuration.json")
        assert config["tile_rows"] == validation["tile_rows"] and config["members"] == 48
        assert config["used_latitude_indices"] == validation["used_latitude_indices"]
        configs[case], datasets[case], folds[case] = config, folder, jobs
    began = time.monotonic()
    cache = prepare(folds[TRAIN_SCENARIOS[0]], args.out)
    manifest = {
        "model": NAME, "configuration": configs, "historical_period": [int(HISTORY_YEARS[0]), int(HISTORY_YEARS[-1])],
        "sources": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in
                    (Path(__file__), HERE / "recent_rain.py")},
    }
    stamp = args.out / "configuration.json"
    if stamp.is_file() and read(stamp) != manifest:
        raise ValueError("Existing run used different inputs")
    write_json(stamp, manifest)
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(run_tile, job, cache, job.core.first_row == 18)
                   for same_rows in zip(*folds.values(), strict=True) for job in same_rows]
        for count, process in enumerate(as_completed(pending), 1):
            print(count, "/", len(pending), process.result(), flush=True)
    result = {case: evaluate(case, datasets[case], configs[case]) for case in TRAIN_SCENARIOS}
    write_json(args.out / "comparison.json", {"folds": result, "seconds": time.monotonic() - began})


if __name__ == "__main__":
    main()
