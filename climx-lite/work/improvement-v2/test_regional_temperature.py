"""Validate a small regional temperature adjustment learned from other public pathways."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import logging
import multiprocessing
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d
import xarray as xr

from native_inputs import STAT_ROOT, THERMAL, WORK
from climx_analog import CLIMX_INDEX_COLUMNS, LAT, LON, annual_indices, calendar_layout, official_file, rnNSE, score_indices, write_json
from future_model import (
    PROJECTION_WINDOW_DAYS, AnalogPlan, ClimateState, analog_plan, daily_bank,
    estimate_tile_moments, learn_gmst, observed_gmst, project_field, seasonal_slope,
)
from bridge_lite_holdout import BLOCK, LITE, native_positions
from future_runner import DIMENSIONS, projected_calendar

RAIN_INDICES = ("Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII")
TEMPERATURE_INDICES = tuple(name for name in CLIMX_INDEX_COLUMNS if name not in RAIN_INDICES)
COARSE_STATS = WORK / "improvement-v2/lite-probe"


@dataclass(frozen=True)
class Patch:
    position: dict[str, np.ndarray]
    trend: dict[str, np.ndarray]
    center: float


@dataclass(frozen=True)
class Job:
    row: int
    columns: tuple[int, ...]
    climate: ClimateState
    plan: AnalogPlan
    patch: Patch


def fit_patch(state: ClimateState, extra: tuple[str, ...]) -> Patch:
    native_state = state.training["ssp370"]
    alignment = state.corrections["lite_to_native_global_offset_kelvin"].item()
    temperatures = (native_state, *(gaussian_filter1d(observed_gmst(COARSE_STATS / name) + alignment,
                                                      3, mode="nearest") for name in extra))
    all_state = np.concatenate(temperatures)
    center = float(all_state.mean())
    initial_center = float(native_state.mean())
    pos, rate = {}, {}
    for name in THERMAL:
        means = [np.load(COARSE_STATS / case / f"{name}_monthly.npy", mmap_mode="r")[..., 0]
                 for case in ("ssp370", *extra)]
        pooled = np.concatenate(means, axis=0)
        delta_native = seasonal_slope(means[0], native_state - initial_center)
        delta_all = seasonal_slope(pooled, all_state - center)
        rate[name] = delta_all - delta_native
        pos[name] = pooled.mean(axis=0) - (means[0].mean(axis=0) + delta_native * (center - initial_center))
    coords = json.loads((COARSE_STATS / "ssp370/manifest.json").read_text())
    cosine = np.cos(np.deg2rad(coords["latitude"]))
    common_pos = np.average(pos["tas"].mean(axis=2), axis=1, weights=cosine)
    common_rate = np.average(rate["tas"].mean(axis=2), axis=1, weights=cosine)
    for name in THERMAL:
        pos[name] -= common_pos[:, None, None]
        rate[name] -= common_rate[:, None, None]
    return Patch(pos, rate, center)


def regional_parameters(values: np.ndarray, lat: np.ndarray, lon: np.ndarray, coarse: dict) -> np.ndarray:
    lat_coarse, lon_coarse = np.asarray(coarse["latitude"]), np.asarray(coarse["longitude"])
    padded_lons = np.r_[lon_coarse[-1] - 360., lon_coarse, lon_coarse[0] + 360.]
    periodic = np.concatenate((values[..., -1:], values, values[..., :1]), axis=-1)
    interp = RegularGridInterpolator((lat_coarse, padded_lons), periodic.transpose(1, 2, 0))
    points = np.stack(np.meshgrid(lat.clip(lat_coarse[0], lat_coarse[-1]), lon, indexing="ij"), axis=-1)
    return interp(points).transpose(2, 0, 1).astype(np.float32)


def projection(job: Job) -> tuple[int, tuple[int, ...], xr.Dataset]:
    native_lat, native_lon = native_positions(np.array([job.row])), native_positions(np.array(job.columns))
    ncols = len(job.columns)
    coords = np.asarray(LAT)[native_lat], np.asarray(LON)[native_lon]
    coarse = json.loads((COARSE_STATS / "ssp370/manifest.json").read_text())
    plan, state = job.plan, job.climate
    inputs = {name: daily_bank(STAT_ROOT, plan, name, native_lat, native_lon) for name in THERMAL}
    moments = estimate_tile_moments(STAT_ROOT, ("ssp370",), state, native_lat, native_lon)
    fields = {
        name: (regional_parameters(job.patch.position[name], *coords, coarse),
               regional_parameters(job.patch.trend[name], *coords, coarse))
        for name in THERMAL
    }
    with xr.open_dataset(official_file(LITE, "hist_train_1932_2014")) as raw:
        history = raw.isel(forcing_scenario=0, lat=[job.row], lon=list(job.columns))[
            ["tasmin", "tasmax"]
        ].sel(time=slice("1961", "1990")).load()
    calendar = projected_calendar()
    years, days, months = calendar_layout(calendar)
    target = state.projected[years]
    signal = (target - job.patch.center).astype(np.float32)
    shape = (2, len(years), 1, BLOCK, ncols, BLOCK)
    running = None
    for i in range(0, 12, 2):
        selected = plan.assignments[years, i:i + 2].T
        daily = xr.Dataset(coords={"time": calendar.values, "lat": history.lat, "lon": history.lon})
        tas = None
        for name in THERMAL:
            weather = project_field(name, inputs[name], selected, days, months, plan.states[selected],
                                    target, moments, True)
            base, slope = fields[name]
            for start in range(0, len(days), PROJECTION_WINDOW_DAYS):
                window = slice(start, start + PROJECTION_WINDOW_DAYS)
                adjustment = .65 * (base[months[window]] + slope[months[window]] * signal[window, None, None])
                weather[:, window] += adjustment.clip(-1.25, 1.25)
            if name == "tas":
                tas = weather
            elif name == "tasmin":
                np.minimum(weather, tas, out=weather)
            elif name == "tasmax":
                np.maximum(weather, tas, out=weather)
                del tas
            daily[name] = (DIMENSIONS, weather.reshape(shape).mean(axis=(3, 5)))
        annual = annual_indices(daily, history, TEMPERATURE_INDICES).fillna(0).astype(np.float64).sum("realization")
        running = annual if running is None else running + annual
    return job.row, job.columns, (running / 12).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(args.baseline.read_text())
    target = baseline["target"]
    other = tuple(baseline["lite_forcing_training"])
    state = learn_gmst(("ssp370",), target, lite_forcing_training=other)
    plan = analog_plan(state, ("ssp370",), 12, matched=False)
    patch = fit_patch(state, other)
    mask, _ = rnNSE._decode_mask()
    land = (mask >= 0).reshape(12, BLOCK, 18, BLOCK).any(axis=(1, 3))
    jobs = [Job(i, tuple(use[start:start + 4]), state, plan, patch)
            for i, row in enumerate(land) if len(use := np.flatnonzero(row))
            for start in range(0, len(use), 4)]
    with xr.open_dataset(WORK / "improvement/lite-validation-16" / f"{target}_lite_truth_indices.nc") as file:
        truth = file[list(TEMPERATURE_INDICES)].load().fillna(0)
    prediction = xr.zeros_like(truth)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for n, future in enumerate(as_completed(pool.submit(projection, job) for job in jobs), start=1):
            row, columns, values = future.result()
            for name in TEMPERATURE_INDICES:
                prediction[name].values[:, row, list(columns)] = values[name].transpose("time", "lat", "lon").values[:, 0]
            if n % 5 == 0 or n == len(jobs):
                logging.info("%d/%d thermal block groups | %.1fs", n, len(jobs), time.perf_counter() - started)
    scores = score_indices(truth, prediction, TEMPERATURE_INDICES)
    projection_scores = baseline["variant_scores"]
    full_diagnostic = np.mean([*(scores[name] for name in TEMPERATURE_INDICES),
                               *(projection_scores[name] for name in RAIN_INDICES)])
    record = {
        "target": target, "temperature_scores": scores, "original_temperature": baseline["variant_summary"]["temperature"],
        "overall_score_implied_by_unchanged_rainfall": float(full_diagnostic),
        "original_total": baseline["variant_summary"]["nNSE"], "total_seconds": time.perf_counter() - started,
    }
    write_json(args.out / "run.json", record)
    logging.info("Thermal patch %s", record)


if __name__ == "__main__":
    main()
