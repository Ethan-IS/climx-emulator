"""Fit seasonal adjustments to daily temperatures and heavy-rain occurrence."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit, logit, ndtr

from prepare_thresholds import MONTH_LENGTHS, TEMPERATURE_THRESHOLDS, cache_dir, exceedance
from prepare_v3 import YEARS
from future_model import ClimateState, monthly_tile, seasonal_slope
from model_v3 import DailyTileModel

FIELDS = ("tasmin", "tasmax", "pr")
BASE_THRESHOLDS = {**TEMPERATURE_THRESHOLDS, "pr": 10.}
PROBABILITY_BANDS = {"tasmin": (-2., 2.), "tasmax": (-2., 2.), "pr": (-3., 4.)}
MEAN_METHODS = {"mean", "seasonal-mean"}
SUPPORTED_METHODS = {
    "tasmin": ("mean", "probability", "seasonal-mean", "seasonal-frequency", "distribution"),
    "tasmax": ("mean", "probability"),
    "pr": ("probability", "conservative", "strong", "seasonal-frequency"),
}


@dataclass(frozen=True)
class Months:
    starts: np.ndarray
    day_counts: np.ndarray
    daily_slots: np.ndarray

    @classmethod
    def from_calendar(cls, years: np.ndarray, months: np.ndarray) -> Months:
        slots = years * 12 + months
        starts = np.flatnonzero(np.r_[True, np.diff(slots) != 0])
        day_counts = np.diff(np.r_[starts, len(slots)])
        np.testing.assert_array_equal(day_counts, MONTH_LENGTHS.ravel())
        return cls(starts, day_counts, slots)


@dataclass
class WeatherMoments:
    counts: dict[str, np.ndarray]
    totals: dict[str, np.ndarray]

    @classmethod
    def create(cls, fields: tuple[str, ...], means: tuple[str, ...], shape: tuple[int, int]) -> WeatherMoments:
        layout = len(YEARS) * 12, *shape
        return cls({name: np.zeros((3, *layout), dtype=np.uint16) for name in fields},
                   {name: np.zeros(layout, dtype=np.float64) for name in means})

    def add(self, fields: dict[str, np.ndarray], months: Months) -> None:
        for name, totals in self.counts.items():
            daily = fields[name] * 86400. if name == "pr" else fields[name]
            low, high = PROBABILITY_BANDS[name]
            center = BASE_THRESHOLDS[name]
            for threshold, stored in zip((center + low, center, center + high), totals, strict=True):
                hits = exceedance(daily, name, threshold)
                counts = np.add.reduceat(hits, months.starts, axis=1, dtype=np.uint16)
                stored += counts.sum(axis=0, dtype=np.uint16)
        for name, totals in self.totals.items():
            batch = np.add.reduceat(fields[name], months.starts, axis=1, dtype=np.float64)
            totals += batch.sum(axis=0)


@dataclass(frozen=True)
class ClimateFit:
    training: np.ndarray
    forecast: np.ndarray
    kernel: np.ndarray
    support: np.ndarray


def climate_fit(state: ClimateState, cases: tuple[str, ...]) -> ClimateFit:
    training = np.concatenate([state.training[name][state.training_years] for name in cases])
    center = training.mean()
    dates = np.tile(YEARS[state.training_years], len(cases))
    distance = ((state.projected[:, None] - training[None, :]) / .60) ** 2
    distance += ((YEARS[:, None] - dates[None, :]) / 27.) ** 2
    distance -= distance.min(axis=1, keepdims=True)
    weights = np.exp(-.5 * distance)
    weights /= weights.sum(axis=1, keepdims=True)
    envelope = np.stack([state.training[name] for name in cases])
    extra = np.maximum(envelope.min(axis=0) - state.projected,
                       state.projected - envelope.max(axis=0)).clip(min=0.)
    confidence = np.exp(-.5 * (extra / .65) ** 2)
    return ClimateFit((training - center).astype(np.float32), (state.projected - center).astype(np.float32),
                      weights.astype(np.float32), confidence.astype(np.float32))


def observed_probability(root: Path, cases: tuple[str, ...], name: str, lat: np.ndarray, lon: np.ndarray,
                         available: np.ndarray) -> np.ndarray:
    days = MONTH_LENGTHS[available, :, None, None]
    if name == "pr":
        stage = monthly_tile(root, cases, name, lat, lon, available)[..., 6]
        return ((stage * np.tile(days + 1, (len(cases), 1, 1, 1)) - .5)
                / np.tile(days, (len(cases), 1, 1, 1))).clip(0., 1.).astype(np.float32)
    arrays = []
    for case in cases:
        source = np.load(cache_dir(root) / case / f"{name}_counts.npy", mmap_mode="r")
        arrays.append((source[:, :, lat[:, None], lon][available] / days).astype(np.float32))
    return np.concatenate(arrays, axis=0)


def climate_probability(observed: np.ndarray, fit: ClimateFit, name: str) -> np.ndarray:
    center = np.clip(observed.mean(axis=0), .003, .997)
    denominator = fit.training @ fit.training + .25**2 * len(fit.training)
    slope = (np.einsum("t,tmij->mij", fit.training, observed, optimize=True) / denominator
             / (center * (1 - center)))
    limits = (-1., 1.) if name == "pr" else (0., 3.)
    np.clip(slope, *limits, out=slope)
    pivot = logit(center)
    trained = expit(pivot + slope * fit.training[:, None, None, None])
    predicted = expit(pivot + slope * fit.forecast[:, None, None, None])
    adjustment = np.einsum("yt,tmij->ymij", fit.kernel, observed - trained, optimize=True)
    return np.clip(predicted + .65 * adjustment, .0001, .9999)


def climate_temperature(observed: np.ndarray, fit: ClimateFit, tile: DailyTileModel, name: str) -> np.ndarray:
    moments = tile.moments[0][name]
    trained = moments.position + moments.trend * fit.training[:, None, None, None]
    predicted = moments.position + moments.trend * fit.forecast[:, None, None, None]
    residual = np.einsum("yt,tmij->ymij", fit.kernel, observed - trained, optimize=True)
    return predicted + .75 * residual


def temperature_distribution(samples: np.ndarray, actual: np.ndarray,
                             climate: ClimateFit, threshold: float) -> np.ndarray:
    means = samples[..., 0]
    departures = np.log(np.maximum(samples[..., 1], .25))
    mean_base = means.mean(axis=0)
    std_base = departures.mean(axis=0)
    mean_slope = seasonal_slope(means, climate.training).clip(-1.5, 6.)
    std_slope = seasonal_slope(departures, climate.training).clip(-.30, .30)
    fit = climate.training[:, None, None, None]
    projected = climate.forecast[:, None, None, None]
    expected_mean = mean_base + mean_slope * projected
    expected_spread = std_base + std_slope * projected
    kernel = climate.kernel
    expected_mean += .65 * np.einsum("yt,tmij->ymij", kernel, means - mean_base - mean_slope * fit, optimize=True)
    expected_spread += .45 * np.einsum("yt,tmij->ymij", kernel, departures - std_base - std_slope * fit, optimize=True)
    training_normal = ndtr((means - threshold) / np.exp(departures))
    forecast_normal = ndtr((expected_mean - threshold) / np.exp(expected_spread))
    residual = np.einsum("yt,tmij->ymij", kernel, actual - training_normal, optimize=True)
    return np.clip(forecast_normal + .60 * residual, 0., 1.)


def seasonal_offset(error: np.ndarray, density: np.ndarray, floor: float) -> np.ndarray:
    bias = error.mean(axis=0) / np.maximum(density.mean(axis=0), floor)
    return np.broadcast_to(bias, error.shape)


def fit_adjustments(root: Path, cases: tuple[str, ...], state: ClimateState, model: DailyTileModel,
                    months: Months, moments: WeatherMoments, members: int,
                    lat: np.ndarray, lon: np.ndarray, methods: dict[str, tuple[str, ...]]) -> dict[tuple[str, str], np.ndarray]:
    fit = climate_fit(state, cases)
    sample_size = (months.day_counts * members).astype(np.float32)[None, :, None, None]
    weight = fit.support[:, None, None, None]
    output = {}
    for name, kinds in methods.items():
        wanted = set(kinds)
        seasonal_means = None
        if wanted & (MEAN_METHODS | {"distribution"}):
            seasonal_means = monthly_tile(root, cases, name, lat, lon, state.training_years)
        if name in moments.counts:
            observed = observed_probability(root, cases, name, lat, lon, state.training_years)
            expected = climate_probability(observed, fit, name)
            probability = (moments.counts[name] / sample_size).reshape(3, *expected.shape)
            if name == "pr":
                span = np.log(14. / 7.).astype(np.float32)
                density = (probability[0] - probability[2]) / span
                deviation = expected - probability[1]
                error = deviation / np.maximum(density, .028)
                if "probability" in kinds:
                    output[name, "probability"] = (.65 * (.38 + .62 * weight) * error).clip(-.32, .32)
                if "conservative" in kinds:
                    output[name, "conservative"] = (.34 * (.38 + .62 * weight) * error).clip(-.20, .20)
                if "strong" in kinds:
                    output[name, "strong"] = (.94 * (.38 + .62 * weight) * error).clip(-.42, .42)
                if "seasonal-frequency" in kinds:
                    static = seasonal_offset(deviation, density, .028)
                    output[name, "seasonal-frequency"] = (.72 * static).clip(-.32, .32)
            else:
                density = (probability[0] - probability[2]) * .25
                deviation = expected - probability[1]
                if "probability" in kinds:
                    error = deviation / np.maximum(density, .017)
                    output[name, "probability"] = (.65 * (.60 + .40 * weight) * error).clip(-1.1, 1.1)
                if "seasonal-frequency" in kinds:
                    static = seasonal_offset(deviation, density, .017)
                    output[name, "seasonal-frequency"] = (.65 * static).clip(-1.1, 1.1)
                if "distribution" in kinds:
                    expected_shape = temperature_distribution(seasonal_means, observed, fit, BASE_THRESHOLDS[name])
                    static = seasonal_offset(expected_shape - probability[1], density, .017)
                    output[name, "distribution"] = (.70 * static).clip(-1.1, 1.1)
        if wanted & MEAN_METHODS:
            expected_mean = climate_temperature(seasonal_means[..., 0], fit, model, name)
            predicted_mean = (moments.totals[name] / sample_size[0]).reshape(expected_mean.shape)
            deviation = expected_mean - predicted_mean
            if "mean" in kinds:
                output[name, "mean"] = (.65 * (.60 + .40 * weight) * deviation).clip(-1.1, 1.1)
            if "seasonal-mean" in kinds:
                static = np.broadcast_to(deviation.mean(axis=0), deviation.shape)
                output[name, "seasonal-mean"] = (.80 * static).clip(-1.1, 1.1)
    return {key: values.reshape(-1, len(lat), len(lon)).astype(np.float32) for key, values in output.items()}


def correct_days(values: np.ndarray, amount: np.ndarray, name: str,
                 months: Months, temperature: np.ndarray | None) -> np.ndarray:
    corrected = np.empty_like(values)
    for first in range(0, len(months.daily_slots), 730):
        part = slice(first, first + 730)
        daily = values[:, part]
        shift = amount[months.daily_slots[part]]
        if name == "pr":
            relative = np.maximum(daily * 8640., 1e-7)
            taper = np.maximum(1. - np.abs(np.log(relative)) / np.log(4.).astype(np.float32), 0.)
            corrected[:, part] = daily * np.exp(shift * taper)
        else:
            difference = np.abs(daily - BASE_THRESHOLDS[name])
            taper = np.maximum(1. - difference / 6., 0.)
            corrected[:, part] = daily + shift * taper
    if name == "tasmin":
        np.minimum(corrected, temperature, out=corrected)
    elif name == "tasmax":
        np.maximum(corrected, temperature, out=corrected)
    return corrected
