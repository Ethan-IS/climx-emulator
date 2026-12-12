"""Estimate and calibrate the coldest nights separately from monthly means."""
from __future__ import annotations

import numpy as np

from joint_temperature import climate_weights
from night_cold_archive import CACHE
from night_targets import WITH_EXTREMES, blocks, panel, smooth_response
from regional_temperature import ANCHORS, START_MONTHS, interpolate
from weather_statistics import BASE, COLD, FUTURE, HISTORY, MEAN, PAST, THRESHOLDS

TAIL = "night-independent-cold-tail"
TAIL_SHRUNK = "night-independent-cold-tail-shrunk"
MODES = (TAIL, TAIL_SHRUNK)
STRENGTHS = {TAIL: .78, TAIL_SHRUNK: .43}


def observed_minimum(tile, zones, goal):
    daily, _, climate, dates = panel(tile, zones)
    rows, cols = tile.latitude_slots, tile.longitude_slots
    minima = []
    for case in (HISTORY, *tile.training):
        array = np.load(CACHE / case / "minimum.npy", mmap_mode="r")
        allowed = np.ones(len(PAST), dtype=bool) if case == HISTORY else tile.state.training_years
        sample = array[:, :, rows[:, None], cols].reshape(len(array), 12, -1)
        minima.append(blocks(sample, allowed))
    difference = np.concatenate(minima) - daily[..., COLD]
    if not np.isfinite(difference).all() or np.max(difference) > .001:
        raise ValueError("The monthly minimum archive is inconsistent with the training weather")
    historical = dates < FUTURE[0]
    recent = np.where(historical, .91 * np.exp2((dates - 2014) / 30.), 1.).astype(np.float32)
    recent /= recent.sum()
    center = float(np.sum(recent * climate))
    deviation = (climate - center).astype(np.float32)
    level = np.einsum("y,ymc->mc", recent, difference, optimize=False)
    departure = difference - level
    drift = np.einsum("y,ymc->mc", recent * deviation, departure, optimize=False)
    drift /= float(np.sum(recent * deviation ** 2) + .56 ** 2)
    drift = drift.clip(-.55, .55)
    projected = tile.state.projected[ANCHORS].astype(np.float32)
    kernel, _ = climate_weights(climate, dates, historical, projected, FUTURE[ANCHORS])
    residual = departure - deviation[:, None, None] * drift
    adjustment = np.einsum("yt,tmc->ymc", kernel, residual, optimize=False)
    coldest_gap = level + .65 * (projected - center)[:, None, None] * drift + .35 * adjustment
    return goal.expected[..., COLD] + coldest_gap.clip(-14., -.01)


def simulated_minimum(series):
    cold = np.minimum.reduceat(series, START_MONTHS, axis=1)
    return cold.sum(axis=0, dtype=np.float64).reshape(len(ANCHORS), 12, -1) - BASE * len(series)


def refit(tile, goal, existing, expected, observed, derivatives, modes):
    """Fit a cold-tail movement while holding the monthly mean response in place."""
    shape = (len(FUTURE), 12, -1, 4)
    previously = existing[WITH_EXTREMES].reshape(shape)
    actual_cold = observed + BASE
    active = (.12 + .88 * goal.cold_season) * np.sqrt(goal.support[:, None, None])
    frost = np.maximum(1. - np.abs(actual_cold - THRESHOLDS[0]) / 4.5, 0.)
    warm = np.maximum(1. - np.abs(actual_cold - THRESHOLDS[1]) / 4.5, 0.)
    cold = ((goal.expected[..., COLD] + BASE + 7. - actual_cold) / 8.).clip(0., 1.)
    mean_factor = derivatives[..., MEAN, 3].astype(np.float32)
    current = previously[ANCHORS]
    forecast_shift = current[..., 0] + frost * current[..., 1] + warm * current[..., 2] + cold * current[..., 3]
    target_change = (expected - observed).clip(-1.3, 1.3)
    leverage = (cold - mean_factor).clip(.42, 1.)
    correction = active * (target_change - forecast_shift) / leverage
    trend = smooth_response(tile, correction, goal.support, .44).clip(-.65, .65).astype(np.float32)
    coupling = interpolate(mean_factor)
    result = {}
    for name in modes:
        change = STRENGTHS[name] * trend
        adjusted = previously.copy()
        adjusted[..., 0] -= coupling * change
        adjusted[..., 3] += change
        adjusted[0] = 0.
        result[name] = adjusted.reshape(-1, len(tile.latitude), len(tile.longitude), 4)
    return result
