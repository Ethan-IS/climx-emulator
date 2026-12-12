"""Estimate nighttime climatology and warming response before annual scoring."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit, logit

from joint_temperature import climate_weights
from regional_temperature import ANCHORS, START_MONTHS, interpolate
from weather_statistics import (
    BASE, CACHE, COLD, COUNT, FREEZING, FUTURE, HISTORY, MEAN, PAST, THRESHOLDS, WARM, WIDTHS,
    above, amplitude,
)

MEAN_AND_TREND = "night-mean-trend"
WITH_EXTREMES = "night-mean-trend-extremes"
MODES = (MEAN_AND_TREND, WITH_EXTREMES)
BLOCK = 5
SHAPE_STRENGTH = .66
PROBABILITY_LIMIT = .002


@dataclass(frozen=True)
class Targets:
    expected: np.ndarray
    support: np.ndarray
    cold_season: np.ndarray


def blocks(values, eligible):
    usable = len(values) // BLOCK * BLOCK
    include = eligible[:usable].reshape(-1, BLOCK).all(axis=1)
    out = values[:usable].reshape(-1, BLOCK, *values.shape[1:]).mean(axis=1)
    return out[include]


def panel(tile, zones):
    if tile.target in tile.training or tile.state.holdout_observed is not None:
        raise ValueError("The target scenario cannot enter the temperature fit")
    with np.load(tile.root / "native-historical-gmst.npz") as file:
        positions = np.searchsorted(file["years"], PAST)
        np.testing.assert_array_equal(file["years"][positions], PAST)
        climate = gaussian_filter1d(file["temperature"], 3., mode="nearest")[positions]
    sources = ((HISTORY, climate, PAST, np.ones(len(PAST), dtype=bool)),
               *((case, tile.state.training[case], FUTURE, tile.state.training_years)
                 for case in tile.training))
    actual, area, warming, dates = [], [], [], []
    rows, cols = tile.latitude_slots, tile.longitude_slots
    for case, climate, years, allowed in sources:
        folder = CACHE / case
        local = np.load(folder / "local.npy", mmap_mode="r")[:, :, rows[:, None], cols]
        regional = np.load(folder / "regional.npy", mmap_mode="r")
        actual.append(blocks(local.reshape(len(years), 12, -1, COUNT), allowed))
        area.append(blocks(regional, allowed))
        warming.append(blocks(climate, allowed))
        dates.append(blocks(years, allowed))
    grid = np.concatenate(actual)
    regional = np.concatenate(area)
    return grid, regional[:, :, zones.ravel()], np.concatenate(warming), np.concatenate(dates)


def response(actual, region, signal, warm, weights):
    mean = np.einsum("y,ymc->mc", weights, actual, optimize=False)
    miss = actual - mean
    spread = float(np.sum(weights * signal ** 2))
    raw = np.einsum("y,ymc->mc", weights * signal, miss, optimize=False) / (spread + .025)
    regional = np.einsum("y,ymc->mc", weights * signal, region, optimize=False) / (spread + .035)
    residuals = miss - signal[:, None, None] * raw
    noise = np.einsum("y,ymc,ymc->mc", weights, residuals, residuals, optimize=False)
    effective = .72 / np.sum(weights ** 2)
    uncertainty = noise / max(effective * spread, .10)
    prior = (.27 + .10 * np.abs(regional)) ** 2
    share = (.80 * uncertainty / (uncertainty + prior)).clip(0., .53)
    slope = gaussian_filter1d(raw + share * (regional - raw), .45, axis=0, mode="wrap")
    return mean + warm[:, None, None] * slope, mean + signal[:, None, None] * slope


def probability(observed, signal, warm, weights):
    empirical = observed.clip(PROBABILITY_LIMIT, 1. - PROBABILITY_LIMIT)
    # A blocked sample with events both above and below a threshold identifies its local response.
    reliability = np.sqrt(empirical * (1. - empirical)) + .055
    importance = weights[:, None, None] * reliability
    importance /= importance.sum(axis=0, keepdims=True)
    origin = (importance * signal[:, None, None]).sum(axis=0)
    change = signal[:, None, None] - origin
    log_odds = logit(empirical)
    level = (importance * log_odds).sum(axis=0)
    slope = ((importance * change * (log_odds - level)).sum(axis=0)
             / ((importance * change ** 2).sum(axis=0) + .22 ** 2)).clip(-.35, 2.40)
    fitted = expit(level + change * slope)
    projected = expit(level + (warm[:, None, None] - origin) * slope)
    return projected, fitted


def expected_nights(tile, zones):
    local, regional, climate, dates = panel(tile, zones)
    historical = dates < FUTURE[0]
    prior = np.where(historical, .92 * np.exp2((dates - 2014.) / 28.), 1.).astype(np.float32)
    prior /= prior.sum()
    center = float(np.sum(prior * climate))
    signal = (climate - center).astype(np.float32)
    projected = tile.state.projected[ANCHORS].astype(np.float32)
    warm = projected - center
    kernel, _ = climate_weights(climate, dates, historical, projected, FUTURE[ANCHORS])
    # Each row now spans five years. Convert analogue support from blocks back to weather years.
    gaps = np.abs(np.einsum("ys,s->y", kernel, climate, optimize=False) - projected)
    support = (np.exp(-.5 * (gaps / .46) ** 2) * np.minimum(1., 1. / (4. * np.square(kernel).sum(axis=1))))
    expected = np.empty((len(ANCHORS), *local.shape[1:]), dtype=np.float32)
    mean, fit_mean = response(local[..., MEAN], regional[..., MEAN], signal, warm, prior)
    departure, fit_departure = response(local[..., COLD] - local[..., MEAN],
                                       regional[..., COLD] - regional[..., MEAN], signal, warm, prior)
    expected[..., MEAN] = mean + .42 * np.einsum("yt,tmc->ymc", kernel, local[..., MEAN] - fit_mean, optimize=False)
    expected[..., COLD] = mean + departure + .46 * np.einsum(
        "yt,tmc->ymc", kernel, local[..., COLD] - fit_mean - fit_departure, optimize=False,
    )
    for index in (FREEZING, WARM):
        likely, fitted = probability(local[..., index], signal, warm, prior)
        residual = np.einsum("yt,tmc->ymc", kernel, local[..., index] - fitted, optimize=False)
        expected[..., index] = (likely + .58 * residual).clip(0., 1.)
    cold = expected[..., COLD]
    seasonal = np.exp(-.5 * ((cold - cold.min(axis=1, keepdims=True)) / 6.) ** 2)
    if not np.isfinite(expected).all() or not np.isfinite(support).all():
        raise ValueError(f"Non-finite daily training statistics for {tile.target}")
    return Targets(expected, support.astype(np.float32), seasonal.astype(np.float32))


@njit(cache=True)
def simulate(series, starts, levels):
    """Measure monthly weather and the response of each moment to a daily correction."""
    members, cells, total_days = series.shape
    out = np.zeros((len(starts), cells, COUNT), dtype=np.float64)
    sensitivity = np.zeros((len(starts), cells, COUNT, 4), dtype=np.float64)
    for cell in range(cells):
        for month in range(len(starts)):
            first = starts[month]
            last = starts[month + 1] if month + 1 < len(starts) else total_days
            inv_days = 1. / (last - first)
            pivot = levels[month, cell] + BASE
            for member in range(members):
                coldest = second = third = 500.
                for day in range(first, last):
                    temp = float(series[member, cell, day])
                    if temp < coldest:
                        third, second, coldest = second, coldest, temp
                    elif temp < second:
                        third, second = second, temp
                    elif temp < third:
                        third = temp
                    freeze, freeze_grad = above(temp, THRESHOLDS[0], WIDTHS[0])
                    warm, warm_grad = above(temp, THRESHOLDS[1], WIDTHS[1])
                    component = amplitude(temp, pivot)
                    out[month, cell, MEAN] += (temp - BASE) * inv_days
                    out[month, cell, FREEZING] += freeze * inv_days
                    out[month, cell, WARM] += warm * inv_days
                    sensitivity[month, cell, MEAN, 0] += inv_days
                    sensitivity[month, cell, FREEZING, 0] += freeze_grad * inv_days
                    sensitivity[month, cell, WARM, 0] += warm_grad * inv_days
                    for index in range(3):
                        weighted = component[index] * inv_days
                        sensitivity[month, cell, MEAN, index + 1] += weighted
                        sensitivity[month, cell, FREEZING, index + 1] += freeze_grad * weighted
                        sensitivity[month, cell, WARM, index + 1] += warm_grad * weighted
                out[month, cell, COLD] += (coldest + second + third) / 3. - BASE
                sensitivity[month, cell, COLD, 0] += 1.
                for temp in (coldest, second, third):
                    component = amplitude(temp, pivot)
                    for index in range(3):
                        sensitivity[month, cell, COLD, index + 1] += component[index] / 3.
    return out, sensitivity


def weather_moments(values, goal):
    count, days, _, _ = values.shape
    series = np.ascontiguousarray(values.reshape(count, days, -1).transpose(0, 2, 1))
    pivot = np.ascontiguousarray(goal.expected[..., COLD].reshape(len(START_MONTHS), -1))
    moments, sensitivity = simulate(series, START_MONTHS, pivot)
    return moments.reshape(goal.expected.shape), sensitivity.reshape(*goal.expected.shape, 4)


def smooth_response(tile, sample, support, trend_limit):
    selected = tile.state.projected[ANCHORS].astype(np.float32)
    weights = (.35 + .65 * support).astype(np.float32)
    weights /= weights.sum()
    origin = float(np.sum(weights * selected))
    anomaly = selected - origin
    location = np.einsum("t,t...->...", weights, sample, optimize=False)
    drift = np.einsum("t,t...->...", weights * anomaly, sample - location, optimize=False)
    drift /= float(np.sum(weights * anomaly ** 2) + .32 ** 2)
    location = gaussian_filter1d(location, .46, axis=0, mode="wrap")
    drift = gaussian_filter1d(drift.clip(-trend_limit, trend_limit), .52, axis=0, mode="wrap")
    signal = tile.state.projected.astype(np.float32) - origin
    years = signal.reshape(len(signal), *((1,) * location.ndim))
    return location + years * drift


def fit_residual(tile, goal, simulated, derivatives, modes):
    residual = goal.expected - simulated
    level = smooth_response(tile, residual[..., MEAN].clip(-1.25, 1.25), goal.support, .48)
    center = (.72 * level).clip(-.92, .92).astype(np.float32)
    center[0] = 0.
    columns = np.zeros((*center.shape, 4), dtype=np.float32)
    columns[..., 0] = center
    result = {MEAN_AND_TREND: columns}
    if WITH_EXTREMES in modes:
        miss = residual - derivatives[..., 0] * center[ANCHORS, ..., None]
        miss = miss.clip(np.array([-.85, -.085, -.085, -1.95]), np.array([.85, .085, .085, 1.95]))
        reliability = .42 + .58 * goal.support[:, None, None]
        weights = np.ones_like(miss)
        weights[..., MEAN] = 3.4
        for index in (FREEZING, WARM):
            p = goal.expected[..., index]
            probability = (.04 + 4. * p * (1. - p)).clip(.12, 1.)
            weights[..., index] = probability / .074 ** 2
        weights[..., COLD] = 1.6 * (.12 + .88 * goal.cold_season)
        derivatives = derivatives[..., 1:]
        whitened = derivatives * weights[..., None]
        gram = np.einsum("...ai,...aj->...ij", whitened, derivatives, optimize=False)
        gram += np.diag([1.32, 1.32, 1.70])
        rhs = np.einsum("...ai,...a->...i", whitened, miss, optimize=False)
        shape = np.linalg.solve(gram, rhs[..., None])[..., 0].clip(-.95, .95)
        shape = smooth_response(tile, shape * reliability[..., None], goal.support, .42)
        shape = (SHAPE_STRENGTH * shape).clip(-.65, .65).astype(np.float32)
        shape[0] = 0.
        combined = columns.copy()
        combined[..., 1:] = shape
        result[WITH_EXTREMES] = combined
    shape = (12, len(tile.latitude), len(tile.longitude))
    fitted = {name: values.reshape(-1, *shape[1:], 4) for name, values in result.items() if name in modes}
    pivot = interpolate(goal.expected[..., COLD]).reshape(-1, *shape[1:]).astype(np.float32)
    if not all(np.isfinite(value).all() for value in fitted.values()):
        raise ValueError(f"Non-finite minimum-temperature adjustment for {tile.target}")
    return fitted, pivot


@njit(cache=True)
def add_daily(original, daylight, values, pivots, before, after, fraction):
    result = np.empty_like(original)
    for member in range(original.shape[0]):
        for day in range(original.shape[1]):
            left, right, share = before[day], after[day], fraction[day]
            for cell in range(original.shape[2]):
                current = original[member, day, cell]
                offset = values[left, cell, 0] + share * (values[right, cell, 0] - values[left, cell, 0])
                pivot = pivots[left, cell] + share * (pivots[right, cell] - pivots[left, cell])
                factors = amplitude(current, pivot + BASE)
                for index in range(3):
                    low = values[left, cell, index + 1]
                    coefficient = low + share * (values[right, cell, index + 1] - low)
                    offset += factors[index] * coefficient
                result[member, day, cell] = min(daylight[member, day, cell], current + offset)
    return result


def generate(fields, fitted, pivot, blend, dates):
    minimum = fields["tasmin"]
    mean = fields["tas"]
    count, days, height, width = minimum.shape
    cells = height * width
    return add_daily(minimum.reshape(count, days, cells), mean.reshape(count, days, cells),
                     fitted.reshape(-1, cells, 4), pivot.reshape(-1, cells), blend.lower[dates], blend.upper[dates],
                     blend.fraction[dates]).reshape(minimum.shape)
