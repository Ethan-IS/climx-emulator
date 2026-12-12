"""Fit regional, seasonal duration and storm-tail adjustments to daily rain."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from calibrate_daily import climate_fit
from prepare_v7 import CACHE, region_grid
from rain_spells import (
    DAYS, FEATURE_COUNT, HIGH, LOW, MM_PER_DAY, NEAR_THRESHOLD, REGIMES, ROLL_CUBE, ROLL_PEAK,
    ROLL_SQUARE, RUN_BINS, STAY, TRIAL, WET, WET_EXCESS, advance_rolling, amount, initial_rolling, regime,
)


@dataclass(frozen=True)
class Adjustment:
    occurrence: np.ndarray
    intensity: np.ndarray
    storm: np.ndarray
    storm_scale: np.ndarray


@dataclass(frozen=True)
class Targets:
    continuation: np.ndarray
    wet_rate: np.ndarray
    wet_excess: np.ndarray
    rolling_tail: np.ndarray
    rolling_peak: np.ndarray
    confidence: np.ndarray


def projection(weights: np.ndarray, training: np.ndarray) -> np.ndarray:
    return (weights @ training.reshape(len(training), -1)).reshape((len(weights), *training.shape[1:]))


def continuation(data: np.ndarray) -> np.ndarray:
    return (data[..., STAY:STAY + REGIMES] + .04) / (data[..., TRIAL:TRIAL + REGIMES] + .08)


def wet_rate(data: np.ndarray) -> np.ndarray:
    return data[..., WET] / np.maximum(data[..., DAYS], 1.)


def wet_excess(data: np.ndarray) -> np.ndarray:
    return data[..., WET_EXCESS] / np.maximum(data[..., WET], 1.)


def rolling_tail(data: np.ndarray) -> np.ndarray:
    return data[..., ROLL_CUBE] / np.maximum(data[..., ROLL_SQUARE], 1.)


def log_ratio(next_value: np.ndarray, current: np.ndarray, floor: float) -> np.ndarray:
    return np.log((next_value + floor) / (current + floor))


def fit_targets(tile) -> Targets:
    region, _ = region_grid()
    selected = region[tile.latitude_slots[:, None], tile.longitude_slots]
    local, regional = [], []
    for case in tile.training:
        folder = CACHE / case
        full = np.load(folder / "local.npy", mmap_mode="r")
        pooled = np.load(folder / "regional.npy", mmap_mode="r")
        eligible = tile.state.training_years
        local.append(full[:, :, tile.latitude_slots[:, None], tile.longitude_slots, :][eligible])
        regional.append(pooled[eligible])
    local, regional = np.concatenate(local), np.concatenate(regional)
    climate = climate_fit(tile.state, tile.training)
    kernel = .78 * climate.kernel + .22 / local.shape[0]
    projected, regional_projected = projection(kernel, local), projection(kernel, regional)
    centered, regional_centered = local.mean(axis=0), regional.mean(axis=0)

    def probability(metric) -> np.ndarray:
        near, average = metric(projected), metric(centered)
        anomaly = metric(regional_projected) - metric(regional_centered)
        return np.clip(near + .24 * (anomaly[:, :, selected] - (near - average)), .001, .999)

    def magnitude(metric, floor: float) -> np.ndarray:
        near, average = metric(projected), metric(centered)
        regional_change = log_ratio(metric(regional_projected), metric(regional_centered), floor)
        local_change = log_ratio(near, average, floor)
        adjustment = (.24 * (regional_change[:, :, selected] - local_change)).clip(-.20, .20)
        return np.maximum((near + floor) * np.exp(adjustment) - floor, 0.)

    return Targets(probability(continuation), probability(wet_rate),
                   magnitude(wet_excess, 1.), magnitude(rolling_tail, 4.),
                   magnitude(lambda data: data[..., ROLL_PEAK], 4.), climate.support[:, None, None, None])


def fit_adjustment(goal: Targets, summary: np.ndarray, members: int) -> Adjustment:
    years, seasons, height, width = goal.wet_rate.shape
    data = summary.reshape(years, seasons, height, width, FEATURE_COUNT) / members
    exposure = data[..., TRIAL:TRIAL + REGIMES]
    deviation = goal.continuation - continuation(data)
    # An increase in dry spell continuation pushes a near-threshold day towards dry.
    deviation[..., :RUN_BINS] *= -1.
    marginal = (deviation * exposure).sum(axis=-1) / np.maximum(exposure.sum(axis=-1), 1.)
    target_wet_change = (goal.wet_rate - wet_rate(data)).clip(-.10, .10)
    deviation -= (.88 * marginal - .18 * target_wet_change)[..., None]
    density = data[..., NEAR_THRESHOLD:NEAR_THRESHOLD + REGIMES] / np.maximum(exposure, .1) / (HIGH - LOW)
    reliability = exposure / (exposure + 2.)
    confidence = .65 + .35 * goal.confidence
    occurrence = (.68 * confidence[..., None] * reliability * deviation / np.maximum(density, .065)).clip(-.26, .26)

    typical_storm = rolling_tail(data)
    storm_anomaly = (.62 * log_ratio(goal.rolling_peak, data[..., ROLL_PEAK], 4.)
                     + .38 * log_ratio(goal.rolling_tail, typical_storm, 4.))
    intensity = (.20 * confidence * log_ratio(goal.wet_excess, wet_excess(data), 1.)).clip(-.10, .10)
    storm = (.80 * confidence * storm_anomaly - .65 * intensity).clip(-.27, .27)
    coverage = (wet_rate(data) / .045).clip(.15, 1.)
    return Adjustment(occurrence.reshape(-1, height * width, REGIMES).astype(np.float32),
                      np.expm1(intensity * coverage).reshape(-1, height * width).astype(np.float32),
                      np.expm1(storm * coverage).reshape(-1, height * width).astype(np.float32),
                      np.maximum(typical_storm, 2.).reshape(-1, height * width).astype(np.float32))


@njit(cache=True)
def _apply(values: np.ndarray, slots: np.ndarray, occurrence: np.ndarray, intensity: np.ndarray,
           storm: np.ndarray, storm_scale: np.ndarray, duration_weight: float, storm_weight: float) -> np.ndarray:
    result = np.empty_like(values)
    for member in range(values.shape[0]):
        for cell in range(values.shape[1]):
            raw = values[member, cell]
            rolling = initial_rolling(raw)
            previous, run = False, 0
            for day in range(len(raw)):
                mm = amount(raw, day)
                rolling = advance_rolling(raw, day, rolling)
                wet = mm >= 1.
                slot = slots[day]
                adjusted = mm
                if run and duration_weight and LOW < mm < HIGH:
                    movement = occurrence[slot, cell, regime(previous, run)] * duration_weight
                    taper = 1. - abs(mm - 1.) / (HIGH - 1.)
                    adjusted *= 1. + movement * taper
                if storm_weight and adjusted > 1.:
                    gate = min(max((rolling / storm_scale[slot, cell] - .55) / .65, 0.), 1.)
                    multiplier = 1. + storm_weight * (intensity[slot, cell] + storm[slot, cell] * gate)
                    adjusted = 1. + (adjusted - 1.) * multiplier
                result[member, cell, day] = adjusted / MM_PER_DAY if adjusted != mm else raw[day]
                run = run + 1 if wet == previous else 1
                previous = wet
    return result


def adjust(values: np.ndarray, slots: np.ndarray, fit: Adjustment, duration: float, storm: float) -> np.ndarray:
    members, days, height, width = values.shape
    sequence = np.ascontiguousarray(values.reshape(members, days, height * width).transpose(0, 2, 1))
    adjusted = _apply(sequence, slots, fit.occurrence, fit.intensity, fit.storm, fit.storm_scale, duration, storm)
    return np.ascontiguousarray(adjusted.transpose(0, 2, 1)).reshape(members, days, height, width)
