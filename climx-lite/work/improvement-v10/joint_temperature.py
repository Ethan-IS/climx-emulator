"""Fit daily temperature changes against multiple climate-statistic targets."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from prepare_v3 import DAYS_IN_MONTH, DONOR_YEARS, YEARS
from run_v8 import indices_xclim

TEMPERATURE = ("tasmin", "tasmax")
ANCHORS = np.array([2, 9, 18, 28, 38, 48, 58, 68, 77, 84])
MONTH_OF_DAY = np.repeat(np.arange(12), DAYS_IN_MONTH)
SEASONS = ((MONTH_OF_DAY + 1) // 3) % 4
SEASON_LENGTH = np.bincount(SEASONS)
FEATURES = ("mean", "freezing", "warm-day", "percentile", "six-day", "extreme")
FLOORS = np.array([.028, .018, .018, .027, .022, .095], dtype=np.float32)
LOSS_WEIGHT = np.array([.40, 1., 1., .55, .95, .75], dtype=np.float32)
MODES = ("joint", "joint-conservative")


@njit(cache=True, inline="always")
def probability(margin, width):
    scaled = margin / width
    radius = np.sqrt(1. + scaled * scaled)
    return .5 + .5 * scaled / radius, .5 / (width * radius * radius * radius)


@njit(cache=True)
def summarize(weather, climate_center, threshold, direction, warm_limit, gradients):
    """Return seasonal losses and the daily transform's local Jacobian."""
    years, cells, _ = weather.shape
    values = np.zeros((years, 4, cells, len(FEATURES)), dtype=np.float32)
    jacobian = np.zeros((years, 4, cells, len(FEATURES), 2), dtype=np.float32)
    for year in range(years):
        for cell in range(cells):
            margins = np.zeros(6, dtype=np.float32)
            bases = np.zeros(6, dtype=np.float32)
            extremes = np.full(4, -1.e8, dtype=np.float32)
            for day in range(365):
                month = MONTH_OF_DAY[day]
                season = SEASONS[day]
                temp = weather[year, cell, day]
                anomaly = temp - climate_center[cell, month]
                shape = min(2., max(-2., anomaly / 8.))
                signed = direction * (temp - threshold[cell, day])
                values[year, season, cell, 0] += .1 * anomaly
                if gradients:
                    jacobian[year, season, cell, 0, 0] += .1
                    jacobian[year, season, cell, 0, 1] += .1 * shape
                for index in range(1, 4):
                    margin = temp - 273.15
                    sign = 1.
                    width = .78
                    if index == 2:
                        margin = temp - warm_limit
                    elif index == 3:
                        margin = signed
                        sign = direction
                        width = 1.05
                    hit, velocity = probability(margin, width)
                    values[year, season, cell, index] += hit
                    if gradients:
                        jacobian[year, season, cell, index, 0] += sign * velocity
                        jacobian[year, season, cell, index, 1] += sign * velocity * shape
                slot = day % 6
                margins[slot] = signed
                bases[slot] = shape
                if day >= 5 and season == SEASONS[day - 5]:
                    index = 0
                    for step in range(1, 6):
                        if margins[step] < margins[index]:
                            index = step
                    hit, velocity = probability(margins[index], 1.15)
                    values[year, season, cell, 4] += hit
                    if gradients:
                        jacobian[year, season, cell, 4, 0] += direction * velocity
                        jacobian[year, season, cell, 4, 1] += direction * velocity * bases[index]
                extreme = direction * (temp - 273.15)
                if extreme > extremes[season]:
                    extremes[season] = extreme
                    values[year, season, cell, 5] = .1 * extreme
                    if gradients:
                        jacobian[year, season, cell, 5, 0] = .1 * direction
                        jacobian[year, season, cell, 5, 1] = .1 * shape * direction
            for season in range(4):
                for index in range(5):
                    values[year, season, cell, index] /= SEASON_LENGTH[season]
                    if gradients:
                        jacobian[year, season, cell, index, 0] /= SEASON_LENGTH[season]
                        jacobian[year, season, cell, index, 1] /= SEASON_LENGTH[season]
    return values, jacobian


@dataclass(frozen=True)
class ThermalLoss:
    field: str
    target: np.ndarray
    weights: np.ndarray
    center: np.ndarray
    threshold: np.ndarray
    shape: tuple[int, int]
    confidence: np.ndarray

    def summary(self, weather, gradients=False):
        direction = -1. if self.field == "tasmin" else 1.
        limit = 293.15 if self.field == "tasmin" else 298.15
        return summarize(weather, self.center, self.threshold, direction, limit, gradients)


def climate_weights(fit_climate, fit_year, history, prediction, prediction_year):
    """Balance training years for each forced state without importing evaluation weather."""
    climate = np.asarray(fit_climate, np.float64)
    delta = climate[None, :] - np.asarray(prediction)[:, None]
    dates = fit_year[None, :] - prediction_year[:, None]
    reference_weight = np.where(history, .52 * np.exp2((fit_year - 1990) / 28.), 1.)
    proximity = -.5 * (delta / .59) ** 2 - .5 * (dates / 34.) ** 2
    # Historical weather anchors cool states. Its period is farther back by construction.
    proximity[:, history] += .5 * (dates[:, history] / 34.) ** 2 - .5 * (dates[:, history] / 100.) ** 2
    base = proximity + np.log(reference_weight)
    lower = np.full(len(prediction), -6.)
    upper = -lower
    wanted = prediction.clip(climate.min() + .10, climate.max() - .10)
    for _ in range(24):
        tilt = (upper + lower) * .5
        logs = base + tilt[:, None] * delta
        weights = np.exp(logs - logs.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        over = np.sum(weights * climate, axis=1) >= wanted
        upper = np.where(over, tilt, upper)
        lower = np.where(over, lower, tilt)
    gap = np.abs(np.sum(weights * climate, axis=1) - prediction)
    effective = 1. / np.square(weights).sum(axis=1)
    confidence = np.exp(-.5 * np.square(gap / .36)) * np.clip(effective / 18., .25, 1.)
    return weights.astype(np.float32), confidence.astype(np.float32)


def fit_loss(tile, history, field):
    slots = tile.latitude_slots, tile.longitude_slots
    rows, cols = slots
    shape = len(rows), len(cols)
    count = len(rows) * len(cols)
    month_pool = []
    for case in tile.training:
        cache = np.load(tile.root / case / f"{field}_monthly.npy", mmap_mode="r")
        month_pool.append(cache[..., 0][:, :, rows[:, None], cols].mean(axis=0))
    center = np.ascontiguousarray(np.mean(month_pool, axis=0).reshape(12, count).T)
    percentile = 10. if field == "tasmin" else 90.
    threshold = indices_xclim._percentile_threshold(field, percentile, history, indices_xclim.DEFAULT_BASE_PERIOD)
    threshold = np.ascontiguousarray(threshold.transpose("lat", "lon", "dayofyear").values.reshape(count, 365))
    years = np.arange(1961, 1991)
    with np.load(tile.root / "native-historical-gmst.npz") as values:
        align = np.searchsorted(values["years"], years)
        np.testing.assert_array_equal(values["years"][align], years)
        from scipy.ndimage import gaussian_filter1d
        reference = gaussian_filter1d(values["temperature"], 3, mode="nearest")[align]
    result = ThermalLoss(field, None, None, center, threshold, shape, None)
    observations = []
    climate = [reference]
    dates = [years]
    raw = history[field].values.reshape(len(years), 365, count).transpose(0, 2, 1)
    observations.append(result.summary(np.ascontiguousarray(raw))[0])
    available = tile.state.training_years[DONOR_YEARS - YEARS[0]]
    for case in tile.training:
        source = np.load(tile.root / case / f"{field}_analog-by-latitude.npy", mmap_mode="r")
        data = np.take(source[rows][:, available], cols, axis=3).transpose(1, 0, 3, 2)
        observations.append(result.summary(np.ascontiguousarray(data).reshape(available.sum(), count, 365))[0])
        climate.append(tile.state.training[case][DONOR_YEARS[available] - YEARS[0]])
        dates.append(DONOR_YEARS[available])
    years = np.concatenate(dates)
    weight, confidence = climate_weights(np.concatenate(climate), years, years < 2015,
                                         tile.state.projected[ANCHORS], YEARS[ANCHORS])
    training = np.concatenate(observations)
    target = np.einsum("at,tscf->ascf", weight, training, optimize=True)
    variance = np.einsum("at,tscf->ascf", weight, training * training, optimize=True) - target ** 2
    scale = 1. / np.maximum(FLOORS ** 2 + .28 * variance.clip(0.), 1.e-6)
    return ThermalLoss(field, target, scale * LOSS_WEIGHT, center, threshold, shape, confidence)


def forecast_summary(loss, values):
    members = values.shape[0]
    repeat = ANCHORS[:, None] * 365 + np.arange(365)[None, :]
    shape = members, len(ANCHORS), 365, -1
    selected = values[:, repeat].reshape(shape).transpose(0, 1, 3, 2)
    flattened = np.ascontiguousarray(selected).reshape(members * len(ANCHORS), -1, 365)
    predicted, gradients = loss.summary(flattened, gradients=True)
    return tuple(v.reshape(members, len(ANCHORS), *v.shape[1:]).sum(axis=0, dtype=np.float64)
                 for v in (predicted, gradients))


def fit_transform(loss, predicted, derivative, mode):
    residual = np.clip(loss.target - predicted, -.60, .60)
    weight = loss.weights.copy()
    if mode == "joint-conservative":
        weight[..., 0] *= .25
        weight[..., 1:3] *= .75
    weighted = weight[..., None] * derivative
    normal = np.einsum("...fi,...fj->...ij", weighted, derivative, optimize=True)
    response = np.einsum("...fi,...f->...i", weighted, residual, optimize=True)
    prior = (.65, 1.35) if mode == "joint" else (1.80, 2.20)
    normal[..., 0, 0] += prior[0]
    normal[..., 1, 1] += prior[1]
    fitted = np.linalg.solve(normal, response[..., None])[..., 0]
    fitted *= loss.confidence[:, None, None, None]
    fitted = np.asarray(np.clip(fitted, [-.53, -.55], [.53, .55]), dtype=np.float32)
    return fitted.reshape(len(ANCHORS), 4, *loss.shape, 2)


def interpolate(fitted):
    """Interpolate from season midpoints in each year to avoid abrupt imposed changes."""
    middle = np.array([15., 105., 196., 288.])
    mid_month = np.cumsum(DAYS_IN_MONTH) - DAYS_IN_MONTH / 2.
    # Interpolate all four seasonal climatologies across years independently.
    positions = np.arange(len(YEARS))
    after = np.searchsorted(ANCHORS, positions).clip(1, len(ANCHORS) - 1)
    before = after - 1
    mix = ((positions - ANCHORS[before]) / (ANCHORS[after] - ANCHORS[before])).clip(0., 1.)
    comparison = fitted[before] + (fitted[after] - fitted[before]) * mix[:, None, None, None, None]
    centers = (np.r_[middle[-1] - 365., middle, middle[0] + 365.])
    right = np.searchsorted(centers, mid_month)
    left = right - 1
    blend = (mid_month - centers[left]) / (centers[right] - centers[left])
    first = comparison[:, (left - 1) % 4]
    second = comparison[:, (right - 1) % 4]
    return (first + (second - first) * blend[None, :, None, None, None]).astype(np.float32)


def alter(value, loss, fitted, months, mean):
    out = np.empty_like(value)
    coefficients = fitted.reshape(-1, *loss.shape, 2)
    centers = loss.center.T.reshape(12, *loss.shape)
    for start in range(0, value.shape[1], 365):
        days = slice(start, start + 365)
        slots = months.daily_slots[days]
        correction = coefficients[slots]
        weather = value[:, days]
        distance = (weather - centers[slots % 12]) / 8.
        result = weather + correction[..., 0] + correction[..., 1] * distance.clip(-2., 2.)
        if loss.field == "tasmin":
            np.minimum(result, mean[:, days], out=out[:, days])
        else:
            np.maximum(result, mean[:, days], out=out[:, days])
    return out
