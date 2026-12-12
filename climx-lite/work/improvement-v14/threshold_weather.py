"""Fit threshold probabilities using training-weather anomalies at the native grid."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from threshold_archive import CACHE, CUTOFFS, LEVELS, MIDDLE, OFFSETS, POINTS, exceedance
from history_temperature import CACHE as MONTHLY_HISTORY
from joint_temperature import climate_weights
from native_inputs import DAYS_IN_MONTH
from night_targets import blocks, panel, probability, response, smooth_response
from regional_temperature import ANCHORS, START_MONTHS, interpolate
from weather_statistics import BASE, FUTURE, HISTORY, MEAN, PAST

CENTERED = "centered-thresholds"
CONSENSUS = "threshold-consensus"
MODES = (CENTERED, CONSENSUS)
BAND = 3.


@dataclass(frozen=True)
class Goals:
    transported: np.ndarray
    direct: np.ndarray
    support: np.ndarray


def local_panel(tile, field, minimum):
    if field == "tasmin":
        return minimum
    rows, cols = tile.latitude_slots, tile.longitude_slots
    output = []
    for name in (HISTORY, *tile.training):
        archived = name == HISTORY
        path = MONTHLY_HISTORY / f"{field}.npy" if archived else tile.root / name / f"{field}_monthly.npy"
        source = np.load(path, mmap_mode="r")[:, :, rows[:, None], cols, 0]
        available = np.ones(len(PAST), dtype=bool) if archived else tile.state.training_years
        output.append(blocks(source.reshape(len(source), 12, -1) - BASE, available))
    return np.concatenate(output)


def observed_frequencies(tile, field):
    rows, cols = tile.latitude_slots, tile.longitude_slots
    output = []
    for name in (HISTORY, *tile.training):
        raw = np.load(CACHE / name / f"{field}.npy", mmap_mode="r")
        lengths = np.repeat(DAYS_IN_MONTH[None, :], len(raw), axis=0)
        if name != HISTORY:
            lengths[-1, -1] -= 1
        counts = raw[:, :, rows[:, None], cols].reshape(len(raw), 12, -1, 2, POINTS)
        values = counts / lengths[:, :, None, None, None].astype(np.float32)
        available = np.ones(len(PAST), dtype=bool) if name == HISTORY else tile.state.training_years
        output.append(blocks(values, available))
    return np.ascontiguousarray(np.concatenate(output))


@njit(cache=True)
def transported_frequency(observed, reference, projected, kernel):
    years, months, cells = projected.shape
    estimate = np.zeros((years, months, cells, 2), dtype=np.float32)
    for year in range(years):
        for month in range(months):
            for cell in range(cells):
                for source in range(len(reference)):
                    margin = reference[source, month, cell] - projected[year, month, cell]
                    upper = np.searchsorted(OFFSETS, margin, side="right")
                    if upper == 0:
                        lower = upper = 0
                        share = 0.
                    elif upper == POINTS:
                        lower = upper = POINTS - 1
                        share = 0.
                    else:
                        lower = upper - 1
                        share = (margin - OFFSETS[lower]) / (OFFSETS[upper] - OFFSETS[lower])
                    weight = kernel[year, source]
                    curve = observed[source, month, cell]
                    for kind in range(2):
                        estimate[year, month, cell, kind] += weight * (
                            curve[kind, lower] + share * (curve[kind, upper] - curve[kind, lower])
                        )
    return estimate


def learn(tile, regions, field):
    night, group, climate, date = panel(tile, regions)
    actual = local_panel(tile, field, night[..., MEAN])
    future = tile.state.projected[ANCHORS].astype(np.float32)
    historical = date < FUTURE[0]
    prior = np.where(historical, .90 * np.exp2((date - 2014.) / 28.), 1.).astype(np.float32)
    prior /= prior.sum()
    center = float(prior @ climate)
    signal = (climate - center).astype(np.float32)
    projected, fitted = response(night[..., MEAN], group[..., MEAN], signal, future - center, prior)
    if field == "tasmax":
        # Fit the day--night separation separately so a short warm season does not set its slope.
        separation = actual - night[..., MEAN]
        widened, studied = response(separation, separation, signal, future - center, prior)
        projected += widened
        fitted += studied
    kernel, _ = climate_weights(climate, date, historical, future, FUTURE[ANCHORS])
    remainder = actual - fitted
    smooth = np.einsum("ys,smc->ymc", kernel, remainder, optimize=False)
    projected += .26 * smooth
    # Remove each observed block's local mean fluctuation before transferring its daily histogram.
    source = fitted + .83 * remainder
    frequencies = observed_frequencies(tile, field)
    estimate = transported_frequency(frequencies, source, projected, kernel)
    condition = np.ascontiguousarray(frequencies[..., MIDDLE])
    direct = np.empty_like(estimate)
    for i in range(2):
        trend, history = probability(condition[..., i], signal, future - center, prior)
        direct[..., i] = trend + .35 * np.einsum("ys,smc->ymc", kernel, condition[..., i] - history, optimize=False)
    position_error = abs(kernel @ climate - future)
    effective = 1. / np.square(kernel).sum(axis=1)
    support = (np.exp(-.5 * (position_error / .40) ** 2) * np.clip(effective / 6., .32, 1.)).astype(np.float32)
    if not np.isfinite(estimate).all() or not np.isfinite(direct).all():
        raise ValueError(f"Non-finite {field} thresholds for {tile.target}")
    return Goals(estimate.clip(0., 1.), direct.clip(0., 1.), support)


def observe(values, field):
    members, days, height, width = values.shape
    shape = (len(START_MONTHS), height * width)
    total = np.zeros((*shape, 2 * POINTS), dtype=np.uint16)
    for member in values.reshape(members, days, -1):
        exceedance(member, START_MONTHS, LEVELS[field].ravel(), total)
    lengths = np.diff(np.r_[START_MONTHS, days])
    return (total / lengths[:, None, None]).reshape(len(ANCHORS), 12, -1, 2, POINTS)


@njit(cache=True)
def displacement(curve, desired):
    out = np.zeros(len(curve), dtype=np.float32)
    for cell in range(len(curve)):
        row = curve[cell]
        residual = desired[cell] - row[MIDDLE]
        if abs(residual) <= .0005:
            continue
        slope = max((row[MIDDLE - 2] - row[MIDDLE + 2]) / 1.3, .015)
        conversion = residual / slope
        lower, upper = 0, POINTS - 1
        while upper - lower > 1:
            mid = (lower + upper) // 2
            if row[mid] >= desired[cell]:
                lower = mid
            else:
                upper = mid
        width = row[lower] - row[upper]
        if width > .0015 and row[upper] <= desired[cell] <= row[lower]:
            q = (row[lower] - desired[cell]) / width
            offset = OFFSETS[lower] + q * (OFFSETS[upper] - OFFSETS[lower])
            if abs(offset) < 1.4:
                conversion = .78 * (-offset / (1. - abs(offset) / BAND)) + .22 * conversion
        out[cell] = conversion
    return out


def solve(tile, goals, baseline, models):
    support = goals.support[:, None, None, None]
    flat = np.ascontiguousarray(baseline.reshape(-1, POINTS))
    probability_before = baseline[..., MIDDLE]
    transported = goals.transported - probability_before
    direct = goals.direct - probability_before
    identified = (transported * direct > 0.)
    limited = np.where(identified, np.minimum(abs(transported), abs(direct)), 0.)
    targets = {
        CENTERED: probability_before + (.80 * transported + .20 * direct) * (.47 + .53 * support),
        CONSENSUS: probability_before + np.copysign(.88 * limited, transported) * support,
    }
    result = {}
    for model in models:
        desired = np.ascontiguousarray(targets[model].clip(0., 1.).ravel())
        sample = (.74 * displacement(flat, desired)).reshape(goals.direct.shape).clip(-.86, .86)
        values = .74 * smooth_response(tile, sample, goals.support, .43) + .26 * interpolate(sample)
        values = values.clip(-.86, .86).astype(np.float32)
        values[0] = 0.
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite threshold temperature shifts for {tile.target}")
        result[model] = np.ascontiguousarray(values.reshape(86 * 12, -1, 2))
    return result


@njit(cache=True)
def transform(original, mean, coefficients, below, after, fraction, cutoff_a, cutoff_b, minimum):
    out = np.empty_like(original)
    for member in range(original.shape[0]):
        for day in range(original.shape[1]):
            lo, hi, part = below[day], after[day], fraction[day]
            for cell in range(original.shape[2]):
                before = original[member, day, cell]
                delta = 0.
                for kind, pivot in enumerate((cutoff_a, cutoff_b)):
                    amplitude = 1. - abs(before - pivot) / BAND
                    if amplitude > 0.:
                        change = coefficients[lo, cell, kind] + part * (
                            coefficients[hi, cell, kind] - coefficients[lo, cell, kind]
                        )
                        delta += change * amplitude
                adjusted = before + delta
                constraint = mean[member, day, cell]
                out[member, day, cell] = min(constraint, adjusted) if minimum else max(constraint, adjusted)
    return out


def alter(original, mean, coefficients, blend, dates, field):
    n, days, height, width = original.shape
    spatial = (n, days, height * width)
    return transform(original.reshape(spatial), mean.reshape(spatial), coefficients, blend.lower[dates],
                     blend.upper[dates], blend.fraction[dates], *CUTOFFS[field], field == "tasmin").reshape(original.shape)
