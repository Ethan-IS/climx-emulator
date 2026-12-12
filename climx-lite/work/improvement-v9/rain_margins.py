"""Fit emitter-conditioned daily rain occurrence and amount to their seasonal climatology."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np
from numba import njit
import xarray as xr

from reference_v9 import ADDITIONAL_HOLDOUT, TEST_SCENARIO, TRAIN_SCENARIOS, WORK, matched_jobs, v7_reference
from prepare_aerosols import CACHE as AEROSOL_CACHE
from rain_aerosol import aerosol, calibrated, conditional_kernel, donor_data, weighted_weather
from run_v8 import (
    DIMENSIONS, RAIN, Months, calendar_layout, digest, equivalent_annual_indices, history_for, indices_xclim,
    projected_calendar, read, safe_workers, write_indices, write_json,
)
from run_v9 import BASE, SOURCE_FILES, base_parameters, rain_baseline
from calibrate_daily import climate_fit
from calibrate_spells import Adjustment, adjust
from prepare_v7 import region_grid
from rain_spells import DAYS, HIGH, LOW, MM_PER_DAY, WET, WET_EXCESS, seasons


MODE = "aerosol-margins"
SUPPORTED = "aerosol-supported"
MARGINAL_MODES = (MODE, SUPPORTED)
MARGINAL_SOURCES = (*SOURCE_FILES, "improvement-v9/rain_margins.py")
COUNT, OCCUR, AMOUNT, BOUNDARY = range(4)


@njit(cache=True)
def accumulate_margins(rain: np.ndarray, season: np.ndarray, totals: np.ndarray) -> None:
    for member in range(rain.shape[0]):
        for day in range(rain.shape[1]):
            for cell in range(rain.shape[2]):
                mm = max(rain[member, day, cell] * MM_PER_DAY, np.float32(0.))
                group = season[day]
                totals[group, cell, COUNT] += 1.
                totals[group, cell, OCCUR] += mm >= 1.
                totals[group, cell, AMOUNT] += max(mm - 1., 0.)
                totals[group, cell, BOUNDARY] += LOW <= mm <= HIGH


def learn_margins(tile) -> np.ndarray:
    if tile.target in tile.training:
        raise ValueError("The target observations must be withheld")
    grid, _ = region_grid()
    zones = grid[tile.latitude_slots[:, None], tile.longitude_slots].ravel()
    local, _, forced = donor_data(tile)
    local = local.reshape(len(local), 4, len(zones), -1)[..., [DAYS, WET, WET_EXCESS]]
    projected = aerosol(tile.target)
    climate = climate_fit(tile.state, tile.training)
    expected = np.empty((4, len(zones), 3), dtype=np.float64)
    for zone in np.unique(zones):
        cells = np.flatnonzero(zones == zone)
        for season in range(4):
            sample = local[:, season, cells]
            weighted = conditional_kernel(climate.kernel, forced[:, season, zone], projected[:, season, zone])
            weight = .78 * weighted + .22 / len(local)
            expected[season, cells] = weighted_weather(weight, sample).sum(axis=0, dtype=np.float64)
    return expected


def calibrate_margins(job, raw, base: Adjustment, layout, slots) -> tuple[Adjustment, dict]:
    tile = job.core
    season = seasons(layout[2])
    cells = len(tile.latitude) * len(tile.longitude)
    generated = np.zeros((4, cells, 4), dtype=np.float64)
    for first in range(0, tile.options[0].members, tile.batch):
        weather = adjust(raw(first), slots, base, 1., 1.)
        accumulate_margins(weather.reshape(*weather.shape[:2], cells), season, generated)
    expected = learn_margins(tile)
    simulated_occurrence = generated[..., OCCUR] / np.maximum(generated[..., COUNT], 1.)
    observed_occurrence = expected[..., OCCUR] / np.maximum(expected[..., COUNT], 1.)
    simulated_amount = generated[..., AMOUNT] / np.maximum(generated[..., OCCUR], 1.)
    observed_amount = expected[..., AMOUNT] / np.maximum(expected[..., OCCUR], 1.)
    density = generated[..., BOUNDARY] / np.maximum(generated[..., COUNT], 1.) / (HIGH - LOW)
    coverage = (simulated_occurrence / .06).clip(.15, 1.)
    frequency = (.48 * (observed_occurrence - simulated_occurrence) / np.maximum(density, .080)).clip(-.23, .23)
    intensity = (.48 * coverage * (np.log1p(observed_amount) - np.log1p(simulated_amount))).clip(-.18, .18)
    frequency, intensity = (np.tile(values, (86, 1)).astype(np.float32) for values in (frequency, intensity))
    if not np.isfinite(frequency).all() or not np.isfinite(intensity).all():
        raise ValueError("Invalid seasonal precipitation targets")
    diagnostics = {"mean_abs_frequency_shift": float(np.abs(frequency).mean()),
                   "mean_abs_log_intensity_shift": float(np.abs(intensity).mean()),
                   "changed_frequency_cells": int(np.count_nonzero(frequency)),
                   "changed_intensity_cells": int(np.count_nonzero(intensity))}
    return calibrated(base, (frequency, intensity)), diagnostics


def forcing_confidence(tile) -> np.ndarray:
    # Dampen the correction as the projected warming leaves the observed training envelope.
    support = climate_fit(tile.state, tile.training).support
    return np.minimum(support / .95, 1.).astype(np.float32) ** 2


def taper(job, original: Adjustment, selected: Adjustment) -> Adjustment:
    strength = forcing_confidence(job.core)
    if np.all(strength == 1.):
        return selected
    weights = np.repeat(strength, 4)[:, None]
    return Adjustment(
        original.occurrence + weights[..., None] * (selected.occurrence - original.occurrence),
        original.intensity + weights * (selected.intensity - original.intensity),
        original.storm,
        original.storm_scale,
    )


def run_tile(job, reference: Path | None, replay: bool, method: str, cached_fit: Path | None) -> dict:
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    names = (method, BASE) if replay or reference is None else (method,)
    paths = {name: tile.output / f"{stem}-{name}.nc" for name in names}
    params = tile.output / f"{stem}-aerosol-parameters.npz"
    receipt = tile.output / f"{stem}-check.json"
    if receipt.is_file() and params.is_file() and all(path.is_file() for path in paths.values()):
        return read(receipt)
    started = time.monotonic()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    slots = layout[0] * 4 + seasons(layout[2])
    raw = rain_baseline(job, layout, months)
    prior = base_parameters(job, raw, slots, reference)
    if cached_fit is None:
        selected, fitted = calibrate_margins(job, raw, prior, layout, slots)
    else:
        with np.load(cached_fit / f"{stem}-aerosol-parameters.npz", allow_pickle=False) as saved:
            selected = Adjustment(**{key: saved[f"{MODE}-{key}"] for key in Adjustment.__dataclass_fields__})
        fitted = read(cached_fit / f"{stem}-check.json")["aerosol_effects"][MODE].copy()
    if method == SUPPORTED:
        selected = taper(job, prior, selected)
        strength = forcing_confidence(tile)
        fitted["mean_climate_support_weight"] = float(strength.mean())
        fitted["minimum_climate_support_weight"] = float(strength.min())
    adjustments = {method: selected, BASE: prior}
    fit_seconds = time.monotonic() - started
    history = history_for(tile)
    indices_xclim._PERCENTILE_CACHE.clear()
    coordinates = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    members = tile.options[0].members
    totals = {}
    for first in range(0, members, tile.batch):
        rain = raw(first)
        for name in names:
            forecast = adjust(rain, slots, adjustments[name], 1., 1.)
            if not np.isfinite(forecast).all() or np.any(forecast < 0.):
                raise ValueError(f"Invalid daily rain at {tile.first_row}")
            daily = xr.Dataset({"pr": (DIMENSIONS, forecast)}, coords=coordinates)
            annual = equivalent_annual_indices(daily, history, group_years=tile.index_years, columns=RAIN)
            subtotal = annual.fillna(0).astype(np.float64).sum("realization")
            totals[name] = subtotal if first == 0 else totals[name] + subtotal
            del daily, annual, forecast
    for name, total in totals.items():
        annual = (total / members).astype(np.float32)
        if name == BASE and replay and reference is not None:
            with xr.open_dataset(reference / f"{stem}-v7.nc") as saved:
                xr.testing.assert_equal(annual, saved[list(RAIN)])
        write_indices(annual, paths[name])
    temporary = params.with_suffix(".pending.npz")
    np.savez_compressed(temporary, **{f"{name}-{key}": value for name in names
                                    for key, value in vars(adjustments[name]).items()})
    temporary.replace(params)
    result = {"row": tile.first_row, "fit_seconds": fit_seconds, "seconds": time.monotonic() - started,
              "exact_v8_rain_replay": replay and reference is not None, "aerosol_effects": {method: fitted}}
    write_json(receipt, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--method", choices=MARGINAL_MODES, default=MODE)
    parser.add_argument("--cached-margins", type=Path, help="Reuse an identical untapered aerosol fit")
    parser.add_argument("--replay-rows", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive number of workers")
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, config = matched_jobs(args.target, args.out, args.reference)
    reference = (args.reference or v7_reference(args.target)) if args.target != ADDITIONAL_HOLDOUT else None
    if args.cached_margins:
        prior_fit = read(args.cached_margins / "run.json")["configuration"]
        if (prior_fit["aerosol_methods"] != [MODE] or any(value != prior_fit[key] for key, value in config.items())):
            raise ValueError("The cached margins came from a different native weather fit")
        for name, expected in prior_fit["v9_sources"].items():
            current = WORK / name
            frozen = current.parent / "experiment-sources" / current.name
            if digest(current) != expected and not (frozen.is_file() and digest(frozen) == expected):
                raise ValueError(f"The source of cached margins cannot be verified: {name}")
        config["untapered_configuration_sha256"] = digest(args.cached_margins / "configuration.json")
    config.update(aerosol_methods=[args.method], replay_rows=args.replay_rows,
                  aerosol_training={case: read(AEROSOL_CACHE / case / "configuration.json") for case in config["train"]},
                  aerosol_inference=read(AEROSOL_CACHE / args.target / "configuration.json"),
                  v9_sources={name: digest(WORK / name) for name in MARGINAL_SOURCES})
    manifest = args.out / "configuration.json"
    if manifest.is_file() and read(manifest) != config:
        raise ValueError("Existing tiles were computed with a different seasonal precipitation model")
    write_json(manifest, config)
    done, start = 0, time.monotonic()
    while done < len(jobs):
        wave = jobs[done:done + safe_workers(args.workers)]
        with ProcessPoolExecutor(max_workers=len(wave), mp_context=multiprocessing.get_context("spawn")) as pool:
            work = [pool.submit(run_tile, job, reference, job.core.first_row in args.replay_rows,
                                args.method, args.cached_margins) for job in wave]
            for task in as_completed(work):
                result = task.result()
                done += 1
                print(f"{args.target} adjusted wet-day climatology {done}/{len(jobs)} {result}", flush=True)
    write_json(args.out / "run.json", {"configuration": config, "elapsed_seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
