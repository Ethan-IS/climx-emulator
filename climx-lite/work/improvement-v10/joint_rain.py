"""Joint seasonal loss for wet days, dry spells, and precipitation extremes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d

from joint_temperature import ANCHORS, SEASONS, SEASON_LENGTH, climate_weights, interpolate
from prepare_v3 import DONOR_YEARS, YEARS
from run_v8 import indices_xclim

MM_PER_DAY = 86400.
METRICS = ("wet-day", "heavy-day", "dry-run", "wet-run", "five-day-peak", "upper-tail", "wet-intensity")
MODE = "joint-rain"
REGULARIZED = "joint-rain-regularized"
FLOORS = np.array([.020, .014, .11, .065, .14, .16, .11], dtype=np.float32)
LOSS_WEIGHT = np.array([.24, .96, 1., .90, .80, .85, .75], dtype=np.float32)
PENALTY = np.array([1.1, 1.65, 2.3, 2.15], dtype=np.float32)
CAP = np.array([.20, .09, .15, .22], dtype=np.float32)


@njit(cache=True, inline="always")
def hit(value, threshold, width):
    relative = (value / threshold - 1.) / width
    if relative <= -1.:
        return 0., 0.
    if relative >= 1.:
        return 1., 0.
    return .5 + .75 * relative - .25 * relative ** 3, .75 * (1. - relative ** 2) / (width * threshold)


@njit(cache=True, inline="always")
def response(raw, previous, rolling, storm_reference):
    # A bounded occurrence adjustment, two intensity terms, and a persistence term.
    if raw > 0.:
        occurrence = raw * max(0., 1. - abs(np.log(raw)) / .87)
    else:
        occurrence = 0.
    wet_amount = max(raw - 1., 0.)
    high_run = min(1., max(0., (rolling / storm_reference - .38) / .82))
    persistence = min(1., max(-1., (previous - .88) / 1.28))
    return occurrence, wet_amount, wet_amount * high_run, occurrence * persistence


@njit(cache=True)
def summarize(weather, percentile, reference, gradients):
    years, cells, _ = weather.shape
    output = np.zeros((years, 4, cells, len(METRICS)), dtype=np.float32)
    jacobian = np.zeros((years, 4, cells, len(METRICS), 4), dtype=np.float32)
    for year in range(years):
        for cell in range(cells):
            wet = dry = rolling = previous = 0.
            wet_total = np.zeros(4, dtype=np.float32)
            rainy_mean = np.zeros(4, dtype=np.float32)
            deriv_wet = np.zeros(4, dtype=np.float32)
            deriv_dry = np.zeros(4, dtype=np.float32)
            deriv_wet_total = np.zeros((4, 4), dtype=np.float32)
            deriv_rolling = np.zeros(4, dtype=np.float32)
            deriv_rainy_mean = np.zeros((4, 4), dtype=np.float32)
            last_amount = np.zeros(5, dtype=np.float32)
            last_derivatives = np.zeros((5, 4), dtype=np.float32)
            maxima = np.zeros((4, 3), dtype=np.float32)
            for day in range(365):
                season = SEASONS[day]
                raw = weather[year, cell, day]
                wet_reference = reference[season, cell]
                window = day % 5
                rolling += raw - last_amount[window]
                last_amount[window] = raw
                basis = response(raw, previous, rolling, wet_reference)
                # Compact soft thresholds preserve very dry and very wet spell lengths.
                wet_prob, wet_slope = hit(raw, 1., .30)
                heavy_prob, heavy_slope = hit(raw, 10., .30)
                rare_prob, rare_slope = hit(raw, max(percentile[cell, day], .25), .30)
                old_wet, old_dry = wet, dry
                wet = wet_prob * (1. + old_wet)
                dry = (1. - wet_prob) * (1. + old_dry)
                wet_total[season] += wet_prob
                rainy_mean[season] += raw * wet_prob
                output[year, season, cell, 0] += wet_prob
                output[year, season, cell, 1] += heavy_prob
                output[year, season, cell, 5] += raw * rare_prob / wet_reference
                if gradients:
                    for param in range(4):
                        velocity = basis[param]
                        d_wet_prob = wet_slope * velocity
                        deriv_wet[param] = wet_prob * deriv_wet[param] + (1. + old_wet) * d_wet_prob
                        deriv_dry[param] = (1. - wet_prob) * deriv_dry[param] - (1. + old_dry) * d_wet_prob
                        deriv_rolling[param] += velocity - last_derivatives[window, param]
                        last_derivatives[window, param] = velocity
                        deriv_wet_total[season, param] += d_wet_prob
                        deriv_rainy_mean[season, param] += wet_prob * velocity + raw * d_wet_prob
                        jacobian[year, season, cell, 0, param] += d_wet_prob
                        jacobian[year, season, cell, 1, param] += heavy_slope * velocity
                        jacobian[year, season, cell, 5, param] += (rare_prob + raw * rare_slope) * velocity / wet_reference
                if dry > maxima[season, 0]:
                    maxima[season, 0] = dry
                    if gradients:
                        jacobian[year, season, cell, 2] = deriv_dry / (10. + dry)
                if wet > maxima[season, 1]:
                    maxima[season, 1] = wet
                    if gradients:
                        jacobian[year, season, cell, 3] = deriv_wet / (3. + wet)
                if rolling > maxima[season, 2]:
                    maxima[season, 2] = rolling
                    if gradients:
                        jacobian[year, season, cell, 4] = deriv_rolling / (wet_reference + rolling)
                previous = raw
            for season in range(4):
                output[year, season, cell, 0] /= SEASON_LENGTH[season]
                output[year, season, cell, 1] /= SEASON_LENGTH[season]
                output[year, season, cell, 2] = np.log1p(maxima[season, 0] / 10.)
                output[year, season, cell, 3] = np.log1p(maxima[season, 1] / 3.)
                output[year, season, cell, 4] = np.log1p(maxima[season, 2] / reference[season, cell])
                output[year, season, cell, 5] /= SEASON_LENGTH[season] / 3.
                count = wet_total[season] + .5
                mean = rainy_mean[season] / count
                output[year, season, cell, 6] = np.log1p(mean)
                if gradients:
                    for param in range(4):
                        jacobian[year, season, cell, 0, param] /= SEASON_LENGTH[season]
                        jacobian[year, season, cell, 1, param] /= SEASON_LENGTH[season]
                        jacobian[year, season, cell, 5, param] /= SEASON_LENGTH[season] / 3.
                        jacobian[year, season, cell, 6, param] = (
                            deriv_rainy_mean[season, param] - mean * deriv_wet_total[season, param]
                        ) / (count * (1. + mean))
    return output, jacobian


@dataclass(frozen=True)
class RainLoss:
    target: np.ndarray
    weight: np.ndarray
    confidence: np.ndarray
    percentile: np.ndarray
    reference: np.ndarray
    shape: tuple[int, int]


def fit_loss(tile, history):
    rows, cols = tile.latitude_slots, tile.longitude_slots
    shape = len(rows), len(cols)
    cells = len(rows) * len(cols)
    percentile = indices_xclim._percentile_threshold("pr", 95., history, indices_xclim.DEFAULT_BASE_PERIOD)
    percentile = np.ascontiguousarray(percentile.transpose("lat", "lon", "dayofyear").values.reshape(cells, 365))
    percentile = percentile * np.float32(MM_PER_DAY)
    years = np.arange(1961, 1991)
    historical = history.pr.values.reshape(len(years), 365, cells).transpose(0, 2, 1)
    historical = np.ascontiguousarray(historical) * np.float32(MM_PER_DAY)
    reference = np.maximum(4., np.stack([3. * np.mean(percentile[:, SEASONS == season], axis=1)
                                          for season in range(4)])).astype(np.float32)
    with np.load(tile.root / "native-historical-gmst.npz") as values:
        align = np.searchsorted(values["years"], years)
        np.testing.assert_array_equal(values["years"][align], years)
        climate = [gaussian_filter1d(values["temperature"], 3, mode="nearest")[align]]
    dates, observations = [years], [summarize(historical, percentile, reference, False)[0]]
    available = tile.state.training_years[DONOR_YEARS - YEARS[0]]
    for case in tile.training:
        source = np.load(tile.root / case / "pr_analog-by-latitude.npy", mmap_mode="r")
        data = np.take(source[rows][:, available], cols, axis=3).transpose(1, 0, 3, 2)
        weather = np.ascontiguousarray(data).reshape(available.sum(), cells, 365) * np.float32(MM_PER_DAY)
        observations.append(summarize(weather, percentile, reference, False)[0])
        climate.append(tile.state.training[case][DONOR_YEARS[available] - YEARS[0]])
        dates.append(DONOR_YEARS[available])
    years = np.concatenate(dates)
    fit, confidence = climate_weights(np.concatenate(climate), years, years < 2015,
                                      tile.state.projected[ANCHORS], YEARS[ANCHORS])
    training = np.concatenate(observations)
    # Keep the long-run hydroclimate identifiable where the training weather is noisy.
    fit = .74 * fit + .26 * fit.mean(axis=0)
    target = np.einsum("at,tscf->ascf", fit, training, optimize=True)
    variance = np.einsum("at,tscf->ascf", fit, training * training, optimize=True) - target ** 2
    weight = LOSS_WEIGHT / (FLOORS ** 2 + .36 * variance.clip(0.))
    return RainLoss(target, weight, confidence, percentile, reference, shape)


def forecast_summary(loss, values):
    count = values.shape[0]
    indices = ANCHORS[:, None] * 365 + np.arange(365)[None, :]
    pieces = values[:, indices].reshape(count, len(ANCHORS), 365, -1).transpose(0, 1, 3, 2)
    weather = np.ascontiguousarray(pieces).reshape(count * len(ANCHORS), -1, 365) * np.float32(MM_PER_DAY)
    return tuple(value.reshape(count, len(ANCHORS), *value.shape[1:]).sum(axis=0, dtype=np.float64)
                 for value in summarize(weather, loss.percentile, loss.reference, True))


def fit_transform(loss, observed, derivative, mode):
    delta = np.clip(loss.target - observed, -.65, .65)
    weighted = loss.weight[..., None] * derivative
    gram = np.einsum("...fi,...fj->...ij", weighted, derivative, optimize=True)
    target = np.einsum("...fi,...f->...i", weighted, delta, optimize=True)
    multiplier = 1. if mode == MODE else 2.2
    gram += np.diag(PENALTY * multiplier)
    fitted = np.linalg.solve(gram, target[..., None])[..., 0]
    fitted *= (.28 + .72 * loss.confidence[:, None, None, None])
    caps = CAP if mode == MODE else .67 * CAP
    fitted = np.asarray(fitted.clip(-caps, caps), dtype=np.float32)
    return interpolate(fitted.reshape(len(ANCHORS), 4, *loss.shape, 4))


@njit(cache=True)
def transform(weather, slots, calendar_seasons, coefficient, reference):
    adjusted = np.empty_like(weather)
    for member in range(weather.shape[0]):
        for cell in range(weather.shape[1]):
            previous = rolling = 0.
            history = np.zeros(5, dtype=np.float32)
            for day in range(weather.shape[2]):
                mm = weather[member, cell, day] * MM_PER_DAY
                leaving = day % 5
                rolling += mm - history[leaving]
                history[leaving] = mm
                basis = response(mm, previous, rolling, reference[calendar_seasons[day], cell])
                change = 0.
                for param in range(4):
                    change += basis[param] * coefficient[slots[day], cell, param]
                adjusted[member, cell, day] = max(0., mm + change) / MM_PER_DAY
                previous = mm
    return adjusted


def alter(value, loss, fitted, months, seasons):
    count, days, height, width = value.shape
    weather = np.ascontiguousarray(value.reshape(count, days, -1).transpose(0, 2, 1))
    adjusted = transform(weather, months.daily_slots, seasons, fitted.reshape(-1, height * width, 4), loss.reference)
    return np.ascontiguousarray(adjusted.transpose(0, 2, 1)).reshape(value.shape)
