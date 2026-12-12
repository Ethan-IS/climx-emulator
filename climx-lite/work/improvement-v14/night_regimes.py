"""Calibrate nocturnal threshold crossings and short cold spells on daily weather."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from night_regimes_archive import CACHE, COLD_SPELL, LEVELS, WARM, WARM_COUNT
from joint_temperature import climate_weights
from night_cold_fit import observed_minimum
from night_targets import blocks, expected_nights, panel, response, smooth_response
from regional_temperature import ANCHORS, START_MONTHS, interpolate
from weather_statistics import BASE, COLD, FUTURE, HISTORY, MEAN, PAST

TROPICAL = "tropical-night-cdf"
SPELL = "night-cdf-and-cold-spells"
MODES = (TROPICAL, SPELL)
BAND = 3.25
NIGHT_MIN, SPELL_MIN = 5, 6
NIGHT_JAC, SPELL_JAC, MONTH_JAC, FEATURES = 7, 9, 11, 13
OFFSETS = LEVELS - WARM
THRESHOLD_INDEX = WARM_COUNT // 2


@dataclass(frozen=True)
class Targets:
    warm: np.ndarray
    temperature: np.ndarray
    cold_spell: np.ndarray
    cold_season: np.ndarray
    confidence: np.ndarray


@njit(cache=True)
def transport_cdf(source, baseline, projection, kernel):
    """Read the training CDF at the threshold displaced by the warmed climate."""
    times, months, cells = projection.shape
    result = np.zeros((times, months, cells), dtype=np.float32)
    for year in range(times):
        for month in range(months):
            for cell in range(cells):
                frequency = 0.
                for previous in range(len(baseline)):
                    offset = baseline[previous, month, cell] - projection[year, month, cell]
                    curve = source[previous, month, cell]
                    if offset <= OFFSETS[0]:
                        value = curve[0]
                    elif offset >= OFFSETS[-1]:
                        value = curve[-1]
                    else:
                        right = np.searchsorted(OFFSETS, offset, side="right")
                        left = right - 1
                        mix = (offset - OFFSETS[left]) / (OFFSETS[right] - OFFSETS[left])
                        value = curve[left] + mix * (curve[right] - curve[left])
                    frequency += kernel[year, previous] * value
                result[year, month, cell] = frequency
    return result


def expected_regimes(tile, zones):
    physical, area, climate, years = panel(tile, zones)
    night = expected_nights(tile, zones)
    rows, cols = tile.latitude_slots, tile.longitude_slots
    prepared = []
    for source in (HISTORY, *tile.training):
        raw = np.load(CACHE / source / "monthly.npy", mmap_mode="r")
        eligible = np.ones(len(PAST), dtype=bool) if source == HISTORY else tile.state.training_years
        local = raw[:, :, rows[:, None], cols].reshape(len(raw), 12, -1, raw.shape[-1])
        prepared.append(blocks(local, eligible))
    observations = np.ascontiguousarray(np.concatenate(prepared))
    archived = years < FUTURE[0]
    weights = np.where(archived, .85 * np.exp2((years - 2014.) / 28.), 1.).astype(np.float32)
    weights /= weights.sum()
    center = float(np.sum(weights * climate))
    signal = (climate - center).astype(np.float32)
    gcm = tile.state.projected[ANCHORS].astype(np.float32)
    kernel, _ = climate_weights(climate, years, archived, gcm, FUTURE[ANCHORS])
    projected, fitted = response(physical[..., MEAN], area[..., MEAN], signal, gcm - center, weights)
    warm = transport_cdf(np.ascontiguousarray(observations[..., :WARM_COUNT]), fitted, projected, kernel)

    # The synoptic cold spell is distinct from the single lowest night.
    anomaly = observations[..., COLD_SPELL] - physical[..., COLD]
    mean = np.einsum("t,tmc->mc", weights, anomaly, optimize=False)
    drift = np.einsum("t,tmc->mc", weights * signal, anomaly - mean, optimize=False)
    drift /= float(np.sum(weights * signal ** 2) + .48 ** 2)
    drift = drift.clip(-.55, .55)
    train_error = anomaly - mean - signal[:, None, None] * drift
    change = np.einsum("yt,tmc->ymc", kernel, train_error, optimize=False)
    spell = night.expected[..., COLD] + mean + .63 * (gcm - center)[:, None, None] * drift + .4 * change
    low = observed_minimum(tile, zones, night)
    spell = np.maximum(spell, low + .08)
    nearest = np.abs(gcm[:, None] - climate).min(axis=1)
    confidence = (night.support * np.exp(-.5 * (nearest / .50) ** 2)).astype(np.float32)
    if not (np.isfinite(warm).all() and np.isfinite(spell).all() and np.isfinite(low).all()):
        raise ValueError(f"Non-finite nighttime training targets for {tile.target}")
    return Targets(warm.clip(0., 1.), low, spell, night.cold_season, confidence)


@njit(cache=True, inline="always")
def day_bases(values, member, day, cell, first, last, pivot):
    temp = values[member, day, cell]
    average = (float(values[member, max(first, day - 1), cell]) + float(temp)
               + float(values[member, min(last - 1, day + 1), cell])) / 3.
    regime = min(1., max(0., (pivot + 6. - average) / 7.))
    spike = regime * min(1., max(0., (average - temp) / 3.25))
    return average, regime, spike


@njit(cache=True)
def measure_batch(values, pivots):
    members, days, cells = values.shape
    output = np.zeros((len(START_MONTHS), cells, FEATURES), dtype=np.float64)
    for period in range(len(START_MONTHS)):
        first = START_MONTHS[period]
        last = START_MONTHS[period + 1] if period + 1 < len(START_MONTHS) else days
        for cell in range(cells):
            pivot = pivots[period, cell] + BASE
            for member in range(members):
                cold = spell = 500.
                cold_day = spell_day = first
                record = output[period, cell]
                for day in range(first, last):
                    value = values[member, day, cell]
                    for threshold in range(WARM_COUNT):
                        record[threshold] += value > LEVELS[threshold]
                    average, regime, spike = day_bases(values, member, day, cell, first, last, pivot)
                    record[MONTH_JAC] += regime / (last - first)
                    record[MONTH_JAC + 1] += spike / (last - first)
                    if value < cold:
                        cold, cold_day = value, day
                    if average < spell:
                        spell, spell_day = average, day
                record[NIGHT_MIN] += cold - BASE
                record[SPELL_MIN] += spell - BASE
                _, night_regime, night_spike = day_bases(values, member, cold_day, cell, first, last, pivot)
                record[NIGHT_JAC] += night_regime
                record[NIGHT_JAC + 1] += night_spike
                for day in (max(first, spell_day - 1), spell_day, min(last - 1, spell_day + 1)):
                    _, regime, spike = day_bases(values, member, day, cell, first, last, pivot)
                    record[SPELL_JAC] += regime / 3.
                    record[SPELL_JAC + 1] += spike / 3.
        output[period, :, :WARM_COUNT] /= last - first
    return output


def observe(values, goals):
    count, days, _, _ = values.shape
    result = measure_batch(values.reshape(count, days, -1), goals.cold_spell.reshape(len(START_MONTHS), -1))
    return result.reshape(len(ANCHORS), 12, -1, FEATURES)


@njit(cache=True)
def crossing_shift(probabilities, goal):
    result = np.empty(len(probabilities), dtype=np.float32)
    for cell in range(len(probabilities)):
        values = probabilities[cell]
        difference = goal[cell] - values[THRESHOLD_INDEX]
        slope = max(values[1] - values[3], .028)
        linear = difference / slope
        lower, upper = 0, WARM_COUNT - 1
        while upper - lower > 1:
            center = (lower + upper) // 2
            if values[center] >= goal[cell]:
                lower = center
            else:
                upper = center
        width = values[lower] - values[upper]
        if width > .005 and values[upper] <= goal[cell] <= values[lower]:
            part = (values[lower] - goal[cell]) / width
            threshold = OFFSETS[lower] + part * (OFFSETS[upper] - OFFSETS[lower])
            shifted = -threshold / (1. - abs(threshold) / BAND)
            result[cell] = .72 * shifted + .28 * linear
        else:
            result[cell] = linear
    return result


def solve(tile, goals, statistics, modes):
    confidence = (.45 + .55 * goals.confidence)[:, None, None]
    probabilities = np.ascontiguousarray(statistics[..., :WARM_COUNT].reshape(-1, WARM_COUNT))
    warm = crossing_shift(probabilities, np.ascontiguousarray(goals.warm.ravel())).reshape(goals.warm.shape)
    warm = (.72 * warm * confidence).clip(-.78, .78)
    warm = .72 * smooth_response(tile, warm, goals.confidence, .43) + .28 * interpolate(warm)
    warm = warm.clip(-.78, .78).astype(np.float32)
    warm[0] = 0.
    result = {TROPICAL: np.stack((warm, np.zeros_like(warm), np.zeros_like(warm)), axis=-1)}
    if SPELL in modes:
        night = (goals.temperature - statistics[..., NIGHT_MIN]).clip(-1.35, 1.35)
        spell = (goals.cold_spell - statistics[..., SPELL_MIN]).clip(-1.3, 1.3)
        rhs = np.stack((night, spell, np.zeros_like(night)), axis=-1)
        jacobian = np.stack((statistics[..., NIGHT_JAC:NIGHT_JAC + 2],
                             statistics[..., SPELL_JAC:SPELL_JAC + 2],
                             statistics[..., MONTH_JAC:MONTH_JAC + 2]), axis=-2)
        relevant = .16 + .84 * goals.cold_season
        weight = np.stack((relevant, relevant * .85, np.full_like(relevant, 2.8)), axis=-1)
        design = jacobian * weight[..., None]
        matrix = np.einsum("...ai,...aj->...ij", design, jacobian, optimize=False) + np.diag([.49, .64])
        vector = np.einsum("...ai,...a->...i", design, rhs, optimize=False)
        solution = np.linalg.solve(matrix, vector[..., None])[..., 0].clip(-.84, .84)
        cold = .68 * smooth_response(tile, solution * confidence[..., None], goals.confidence, .44)
        cold = cold.clip(-.63, .63).astype(np.float32)
        cold[0] = 0.
        result[SPELL] = np.concatenate((warm[..., None], cold), axis=-1)
    selected = {name: np.ascontiguousarray(result[name].reshape(86 * 12, -1, 3)) for name in modes}
    if not all(np.isfinite(values).all() for values in selected.values()):
        raise ValueError(f"Non-finite nightly calibration for {tile.target}")
    return selected, np.ascontiguousarray(interpolate(goals.cold_spell).reshape(86 * 12, -1))


@njit(cache=True)
def apply_daily(minimum, mean, coefficients, pivot, lower, upper, share, starts, ends, use_spells):
    output = np.empty_like(minimum)
    for member in range(minimum.shape[0]):
        for day in range(minimum.shape[1]):
            a, b, portion = lower[day], upper[day], share[day]
            for cell in range(minimum.shape[2]):
                current = minimum[member, day, cell]
                warm = coefficients[a, cell, 0] + portion * (coefficients[b, cell, 0] - coefficients[a, cell, 0])
                offset = warm * max(0., 1. - abs(current - WARM) / BAND)
                if use_spells:
                    level = pivot[a, cell] + portion * (pivot[b, cell] - pivot[a, cell])
                    _, regime, spike = day_bases(minimum, member, day, cell, starts[day], ends[day], level + BASE)
                    cold = coefficients[a, cell, 1] + portion * (coefficients[b, cell, 1] - coefficients[a, cell, 1])
                    tail = coefficients[a, cell, 2] + portion * (coefficients[b, cell, 2] - coefficients[a, cell, 2])
                    offset += cold * regime + tail * spike
                output[member, day, cell] = min(mean[member, day, cell], current + offset)
    return output


def alter(minimum, mean, coefficients, pivot, blend, dates, month_begins, month_ends, mode):
    count, days, height, width = minimum.shape
    points = height * width
    return apply_daily(minimum.reshape(count, days, points), mean.reshape(count, days, points),
                       coefficients, pivot, blend.lower[dates], blend.upper[dates], blend.fraction[dates],
                       month_begins, month_ends, mode == SPELL).reshape(minimum.shape)
