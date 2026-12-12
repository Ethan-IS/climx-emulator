"""Estimate systematic daily minimum-temperature error conditional on climate and season."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit, logit

from weather_statistics import BASE, CACHE, COLD, FREEZING, FUTURE, HISTORY, MEAN, PAST, WARM, amplitude, summarize
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joint_temperature import climate_weights
from native_inputs import DAYS_IN_MONTH
from prepare_v7 import region_grid
from temperature_check import MonthBlend

MODES = ("regional-bias", "regional-bias-shrunk")
STRENGTH = dict(zip(MODES, (1., .45), strict=True))
ANCHORS = np.array([2, 9, 18, 28, 38, 48, 58, 68, 77, 84])
ANCHOR_DAYS = (ANCHORS[:, None] * 365 + np.arange(365)[None, :]).ravel()
START_MONTHS = (np.arange(len(ANCHORS))[:, None] * 365 + np.r_[0, DAYS_IN_MONTH.cumsum()[:-1]][None, :]).ravel()
FLOOR = np.array([1.35, .036, .036, 1.0], dtype=np.float32)
LOSS_WEIGHT = np.array([.15, 1., 1., .80], dtype=np.float32)
RIDGE = np.array([.85, .85, .65], dtype=np.float32)
LIMITS = np.array([.51, .51, .52], dtype=np.float32)


@dataclass(frozen=True)
class TrainingTargets:
    mean: np.ndarray
    variance: np.ndarray
    relevant_cold: np.ndarray
    confidence: np.ndarray
    shape: tuple[int, int]


@dataclass(frozen=True)
class Correction:
    adjustments: np.ndarray
    pivot: np.ndarray


def expected_weather(actual, weights, climate, projected):
    pivot = float(np.sum(weights * climate))
    signal = climate - pivot
    position = np.einsum("t,t...->...", weights, actual, optimize=False)
    denominator = np.sum(weights * signal ** 2) + .30 ** 2
    rate = np.einsum("t,t...->...", weights * signal, actual - position, optimize=False) / denominator
    delta = (climate - pivot)[:, None, None, None]
    target = (projected - pivot)[:, None, None, None]
    position_logit = logit(position[..., FREEZING:WARM + 1].clip(.0025, .9975))
    probability = expit(position_logit)
    drift = rate[..., FREEZING:WARM + 1] / (probability * (1. - probability))
    drift = drift.clip(-.25, 2.40)
    rate[..., MEAN] = rate[..., MEAN].clip(-1.5, 6.)
    rate[..., COLD] = rate[..., COLD].clip(-1.5, 7.)
    fitted = position + delta * rate
    forecast = position + target * rate
    fitted[..., FREEZING:WARM + 1] = expit(position_logit + delta * drift)
    forecast[..., FREEZING:WARM + 1] = expit(position_logit + target * drift)
    return fitted.astype(np.float32), forecast.astype(np.float32)


def targets(tile, region_selection):
    state = tile.state
    if state.holdout_observed is not None or tile.target in tile.training:
        raise ValueError("Held-out temperatures cannot be used during fitting")
    rows, cols = tile.latitude_slots, tile.longitude_slots
    shape = len(rows), len(cols)
    region_ids = region_selection.ravel()
    groups = np.unique(region_ids)
    region_lookup = np.searchsorted(groups, region_ids)
    with np.load(tile.root / "native-historical-gmst.npz") as raw:
        align = np.searchsorted(raw["years"], PAST)
        np.testing.assert_array_equal(raw["years"][align], PAST)
        historical_climate = gaussian_filter1d(raw["temperature"], 3, mode="nearest")[align]
    active = state.training_years
    climate = np.concatenate([*(state.training[case][active] for case in tile.training), historical_climate]).astype(np.float32)
    years = np.concatenate([*(FUTURE[active] for _ in tile.training), PAST])
    historical = years < FUTURE[0]
    formation = np.where(historical, .82 * np.exp2((years - 2014) / 30.), 1.).astype(np.float32)
    importance = formation / formation.sum()
    expected_climate = state.projected[ANCHORS].astype(np.float32)
    mixture, trust = climate_weights(climate, years, historical, expected_climate, FUTURE[ANCHORS])
    local_years, regional_years = [], []
    for name in (*tile.training, HISTORY):
        stop = slice(None) if name == HISTORY else active
        archive = CACHE / name
        reference = np.load(archive / "local.npy", mmap_mode="r")
        local_years.append(reference[:, :, rows[:, None], cols, :][stop].reshape(-1, 12, np.prod(shape), 4))
        pooled = np.load(archive / "regional.npy", mmap_mode="r")
        regional_years.append(pooled[:, :, groups, :][stop])
    local = np.concatenate(local_years)
    regional = np.concatenate(regional_years)
    projection_train, projection = expected_weather(local, importance, climate, expected_climate)
    fit_groups, _ = expected_weather(regional, importance, climate, expected_climate)
    estimate_local = np.einsum("yt,tmcf->ymcf", mixture, local - projection_train, optimize=False)
    estimate_group = np.einsum("yt,tmrf->ymrf", mixture, regional - fit_groups, optimize=False)
    estimate_group = estimate_group[:, :, region_lookup]
    # The correction to the expected response combines site and regional seasonal evidence.
    local_spread = np.std(local, axis=0)
    group_support = (.18 + .50 * local_spread / (local_spread + FLOOR))[None]
    projected = projection + .53 * estimate_local + .17 * group_support * estimate_group
    projected[..., FREEZING:WARM + 1] = projected[..., FREEZING:WARM + 1].clip(0., 1.)
    variance = np.einsum("yt,tmcf->ymcf", mixture, (local - projection_train) ** 2, optimize=False)
    trajectories = np.stack([state.training[case][ANCHORS] for case in tile.training])
    low, high = trajectories.min(0), trajectories.max(0)
    gap = np.maximum(np.maximum(low - expected_climate, expected_climate - high), 0.)
    relevance = np.exp(-.5 * np.square((projected[..., COLD] - projected[..., COLD].min(axis=1, keepdims=True)) / 5.0))
    confidence = trust * (.25 + .75 * np.exp(-.5 * np.square(gap / .50)))
    if not np.isfinite(projected).all() or not np.isfinite(variance).all():
        raise ValueError("Non-finite thermal calibration targets")
    return TrainingTargets(projected, variance, relevance, confidence.astype(np.float32), shape)


def sample_forecast(weather, training):
    count, days, _, _ = weather.shape
    if days != len(ANCHOR_DAYS):
        raise ValueError("Weather samples do not match the calibration calendar")
    series = np.ascontiguousarray(weather.reshape(count, days, -1).transpose(0, 2, 1))
    pivot = np.ascontiguousarray(training.mean[..., COLD].reshape(len(START_MONTHS), -1))
    reports, gradients = summarize(series, START_MONTHS, pivot, True)
    return reports.reshape(training.mean.shape), gradients.reshape(*training.mean.shape, 3)


def interpolate(estimated):
    years = np.arange(len(FUTURE))
    right = np.searchsorted(ANCHORS, years, side="right").clip(1, len(ANCHORS) - 1)
    left = right - 1
    fraction = ((years - ANCHORS[left]) / (ANCHORS[right] - ANCHORS[left])).clip(0., 1.)
    fraction = fraction.reshape(len(years), *(1,) * (estimated.ndim - 1)).astype(np.float32)
    return estimated[left] + fraction * (estimated[right] - estimated[left])


def calibrate(target, observed, derivative):
    observed = np.asarray(observed, dtype=np.float32)
    derivative = np.asarray(derivative, dtype=np.float32)
    difference = (target.mean - observed).clip(
        np.array([-1.8, -.075, -.075, -2.6]), np.array([1.8, .075, .075, 2.6]),
    )
    weights = LOSS_WEIGHT / (FLOOR ** 2 + .34 * target.variance)
    weights[..., COLD] *= .27 + .73 * target.relevant_cold
    scaled = derivative * weights[..., None]
    gram = np.einsum("...ai,...aj->...ij", scaled, derivative, optimize=False)
    rhs = np.einsum("...ai,...a->...i", scaled, difference, optimize=False)
    gram += np.diag(RIDGE)
    adjustment = np.linalg.solve(gram, rhs[..., None])[..., 0].clip(-LIMITS, LIMITS)
    # Climate support is estimated separately for every forecast anchor.
    adjustment *= .72 * target.confidence[:, None, None, None]
    final = interpolate(adjustment.astype(np.float32))
    final[0] = 0.
    pivot = interpolate(target.mean[..., COLD])
    if not np.isfinite(final).all():
        raise ValueError("Non-finite cold or threshold response")
    return Correction(final.reshape(-1, *target.shape, 3).astype(np.float32),
                      pivot.reshape(-1, *target.shape).astype(np.float32))


@njit(cache=True)
def apply_daily(before, adjustment, pivot, strength):
    output = np.empty_like(before)
    for member in range(before.shape[0]):
        for day in range(before.shape[1]):
            for cell in range(before.shape[2]):
                current = before[member, day, cell]
                factors = amplitude(current, pivot[day, cell] + BASE)
                change = (factors[0] * adjustment[day, cell, 0] + factors[1] * adjustment[day, cell, 1]
                          + factors[2] * adjustment[day, cell, 2])
                output[member, day, cell] = current + strength * change
    return output


def alter(weather, fitted, blend: MonthBlend, mode):
    result = dict(weather)
    minimum = np.empty_like(weather["tasmin"])
    for first in range(365, weather["tasmin"].shape[1], 730):
        part = slice(first, first + 730)
        selected = weather["tasmin"][:, part]
        count, days, height, width = selected.shape
        coefficients = np.stack([blend.apply(fitted.adjustments[..., key], part) for key in range(3)], axis=-1)
        levels = blend.apply(fitted.pivot, part)
        offset = apply_daily(np.ascontiguousarray(selected).reshape(count, days, -1),
                             coefficients.reshape(days, height * width, 3),
                             levels.reshape(days, height * width), STRENGTH[mode])
        minimum[:, part] = offset.reshape(selected.shape)
    minimum[:, :365] = weather["tasmin"][:, :365]
    np.minimum(minimum, weather["tas"], out=minimum)
    result["tasmin"] = minimum
    return result
