"""Learn seasonal daily-rain occurrence and wet-day intensity from regional aerosols."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from prepare_aerosols import CACHE as AEROSOL_CACHE
from prepare_v7 import CACHE as RAIN_CACHE, region_grid
from calibrate_daily import climate_fit
from calibrate_spells import Adjustment, wet_excess, wet_rate
from rain_spells import DAYS, HIGH, LOW, NEAR_THRESHOLD, REGIMES
from prepare_v3 import YEARS


MODES = ("aerosol-kernel", "aerosol-regression")
FEATURE_WEIGHTS = np.array([.25, .25, .50], dtype=np.float64)


def aerosol(case: str) -> np.ndarray:
    values = np.load(AEROSOL_CACHE / case / "seasonal.npy", allow_pickle=False)
    return np.log1p(values.astype(np.float64) / np.array([1e7, 1e8, 1e7]))


def donor_data(tile):
    years = tile.state.training_years
    local, pooled, forcing = [], [], []
    for case in tile.training:
        cached = RAIN_CACHE / case
        full = np.load(cached / "local.npy", mmap_mode="r")
        grid_seasons = full[:, :, tile.latitude_slots[:, None], tile.longitude_slots, :]
        local.append(np.ascontiguousarray(grid_seasons[years]))
        pooled.append(np.load(cached / "regional.npy", mmap_mode="r")[years])
        forcing.append(aerosol(case)[years])
    return np.concatenate(local), np.concatenate(pooled), np.concatenate(forcing)


def conditional_kernel(base: np.ndarray, past: np.ndarray, projected: np.ndarray) -> np.ndarray:
    spread = np.maximum(np.quantile(past, .85, axis=0) - np.quantile(past, .15, axis=0), .35)
    delta = (projected[:, None] - past[None, :]) / spread
    distances = np.sum(delta**2 * FEATURE_WEIGHTS, axis=-1)
    closest = distances.min(axis=1)
    scale = np.exp(-.45 * np.minimum(distances - closest[:, None], 16.))
    selected = base * scale
    selected /= selected.sum(axis=1, keepdims=True)
    support = np.exp(-.25 * closest).clip(.20, 1.)[:, None]
    fraction = .80 * support
    return (fraction * selected + (1. - fraction) * base).astype(np.float32)


def responses(stats: np.ndarray) -> np.ndarray:
    frequency = (stats[..., DAYS] * wet_rate(stats) + .25) / (stats[..., DAYS] + .50)
    return np.stack([logit(frequency.clip(.003, .997)), np.log1p(wet_excess(stats))], axis=-1)


@np.errstate(invalid="ignore", over="ignore", divide="ignore")
def regression_effect(past: np.ndarray, future: np.ndarray, seasonal: np.ndarray,
                      region: np.ndarray, state: np.ndarray, forecast_state: np.ndarray) -> np.ndarray:
    scale = np.maximum(past.std(axis=0), .21)
    center = past.mean(axis=0)
    observed = (past - center) / scale
    projected = (future - center) / scale
    trend = np.linalg.lstsq(state, observed, rcond=1e-7)[0]
    separate = observed - state @ trend
    withheld = projected - forecast_state @ trend
    typical = np.maximum(separate.std(axis=0), .20)
    signals = separate / typical
    future_signals = (withheld / typical).clip(-2., 2.)
    reality = responses(seasonal)
    reference = responses(region).reshape(-1, 1, 2)
    shrink = .20 * len(past) / FEATURE_WEIGHTS
    design = signals.T @ signals + np.diag(shrink)
    prior = reality * .68 + reference * .32
    flattened = prior.reshape(len(prior), -1)
    panel = flattened - state @ np.linalg.lstsq(state, flattened, rcond=1e-7)[0]
    coefficients = np.linalg.solve(design, signals.T @ panel)
    effect = (future_signals @ coefficients).reshape(len(future), seasonal.shape[1], 2)
    if not np.isfinite(effect).all():
        raise ValueError("Non-finite aerosol regression")
    return effect


def weighted_weather(weights: np.ndarray, observations: np.ndarray) -> np.ndarray:
    # Apple Accelerate can leave spurious IEEE flags after finite matrix products.
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        projected = (weights @ observations.reshape(len(observations), -1)).reshape(
            len(weights), *observations.shape[1:]
        )
    if not np.isfinite(projected).all():
        raise ValueError("Non-finite conditional rainfall distribution")
    return projected


def fit_aerosol_effects(tile, names: tuple[str, ...]) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict]:
    if tile.target in tile.training or not set(names).issubset(MODES):
        raise ValueError("Expected an unseen target scenario and recognized aerosol methods")
    land, _ = region_grid()
    zones = land[tile.latitude_slots[:, None], tile.longitude_slots].ravel()
    height, width, size = len(tile.latitude), len(tile.longitude), len(zones)
    local, regional, forcing = donor_data(tile)
    local = local.reshape(len(local), 4, size, -1)
    target = aerosol(tile.target)
    climate = climate_fit(tile.state, tile.training)
    ordinary = (.78 * climate.kernel + .22 / len(local)).astype(np.float32)
    selected_years = YEARS[tile.state.training_years]
    dates = np.tile(selected_years, len(tile.training))
    mean_year = float(dates.mean())
    state = np.column_stack([np.ones(len(dates)), climate.training, (dates - mean_year) / 30.])
    future_state = np.column_stack([np.ones(len(YEARS)), climate.forecast, (YEARS - mean_year) / 30.])
    shifts = {name: np.zeros((len(YEARS), 4, size, 2), dtype=np.float32) for name in names}
    for region in np.unique(zones):
        cells = np.flatnonzero(zones == region)
        for season in range(4):
            observed = local[:, season, cells]
            region_season = regional[:, season, region]
            source = forcing[:, season, region]
            forecast = target[:, season, region]
            reference = weighted_weather(ordinary, observed)
            base_rate = wet_rate(reference)
            base_intensity = np.log1p(wet_excess(reference))
            boundary = reference[..., NEAR_THRESHOLD:NEAR_THRESHOLD + REGIMES].sum(axis=-1)
            density = boundary / np.maximum(reference[..., DAYS], 1.) / (HIGH - LOW)

            if "aerosol-kernel" in shifts:
                weights = conditional_kernel(climate.kernel, source, forecast)
                weights = .78 * weights + .22 / len(local)
                updated = weighted_weather(weights, observed)
                shift = shifts["aerosol-kernel"][:, season, cells]
                shift[..., 0] = wet_rate(updated) - base_rate
                shift[..., 1] = np.log1p(wet_excess(updated)) - base_intensity
                shifts["aerosol-kernel"][:, season, cells] = shift
            if "aerosol-regression" in shifts:
                effect = regression_effect(source, forecast, observed, region_season, state, future_state)
                rate = expit(logit(base_rate.clip(.003, .997)) + effect[..., 0])
                effect[..., 0] = rate - base_rate
                shifts["aerosol-regression"][:, season, cells] = effect

            for effect in shifts.values():
                shift = effect[:, season, cells]
                shift[..., 0] = (.80 * shift[..., 0] / np.maximum(density, .080)).clip(-.16, .16)
                supported = (base_rate / .055).clip(.15, 1.)
                shift[..., 1] = (.58 * shift[..., 1] * supported).clip(-.16, .16)
                effect[:, season, cells] = shift

    effects, info = {}, {}
    for mode, changes in shifts.items():
        if not np.isfinite(changes).all():
            raise ValueError(f"Invalid daily-rain shift for {mode}")
        frequency, intensity = np.moveaxis(changes.reshape(len(YEARS) * 4, height * width, 2), -1, 0)
        effects[mode] = frequency, intensity
        info[mode] = {"mean_abs_frequency_shift": float(np.abs(frequency).mean()),
                      "mean_abs_log_intensity_shift": float(np.abs(intensity).mean()),
                      "changed_frequency_cells": int(np.count_nonzero(frequency)),
                      "changed_intensity_cells": int(np.count_nonzero(intensity))}
    return effects, info


def calibrated(base: Adjustment, effect: tuple[np.ndarray, np.ndarray]) -> Adjustment:
    frequency, intensity = effect
    return Adjustment(
        (base.occurrence + frequency[..., None]).clip(-.42, .42),
        (1. + base.intensity) * np.exp(intensity) - 1.,
        base.storm,
        base.storm_scale,
    )
