"""Fit daily precipitation persistence, amounts, and temperature tails."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from weather_moments import (
    DRY_HALF, DRY_TWO, DRY_WET, DRY_YESTERDAY, HEAVY_COUNT, HEAVY_EXCESS,
    MEAN, TAIL, VARIANCE, WET_HALF, WET_MASS, WET_TWO, WET_WET, WET_YESTERDAY, load_moments,
)
from calibrate_daily import ClimateFit, Months, climate_fit, climate_probability
from future_model import ClimateState

RAIN_MODES = ("wet-frequency", "persistence", "wet-intensity", "storm-excess")
TEMPERATURE_MODES = ("cold-tail", "warm-tail")
CALIBRATIONS = (*RAIN_MODES, *TEMPERATURE_MODES)
FIELDS_FOR = {**dict.fromkeys(RAIN_MODES, "pr"), "cold-tail": "tasmin", "warm-tail": "tasmax"}


@dataclass(frozen=True)
class RainAdjustment:
    log_dry: np.ndarray | None = None
    log_wet: np.ndarray | None = None
    log_intensity: np.ndarray | None = None
    heavy_only: bool = False


@dataclass(frozen=True)
class TemperatureAdjustment:
    center: np.ndarray
    spread: np.ndarray
    shift: np.ndarray


def empirical_rate(hits: np.ndarray, samples: np.ndarray) -> np.ndarray:
    return (hits + .10) / (samples + .20)


def conditional_rate(hits: np.ndarray, trials: np.ndarray, marginal: np.ndarray) -> np.ndarray:
    support = 2.
    return (hits + support * marginal) / (trials + support)


def continuous_response(samples: np.ndarray, fit: ClimateFit, limit: tuple[float, float],
                        residual_strength: float) -> np.ndarray:
    training = fit.training
    pivot = samples.mean(axis=0)
    energy = training @ training + .33**2 * len(training)
    gradient = (np.einsum("t,tmij->mij", training, samples - pivot, optimize=True) / energy).clip(*limit)
    prediction = pivot + fit.forecast[:, None, None, None] * gradient
    trained = pivot + training[:, None, None, None] * gradient
    residual = np.einsum("yt,tmij->ymij", fit.kernel, samples - trained, optimize=True)
    return prediction + residual_strength * residual


def intensity_offset(source_mass: np.ndarray, source_days: np.ndarray,
                     forecast_mass: np.ndarray, forecast_days: np.ndarray,
                     sample_days: np.ndarray, fit: ClimateFit, heavy: bool) -> np.ndarray:
    # Shrink months with few contributing days towards the training climatology.
    floor = 1. if heavy else 1.25
    average = np.maximum(source_mass.sum(axis=0) / np.maximum(source_days.sum(axis=0), 1.), floor)
    observed = np.log((source_mass + 2.5 * average) / (source_days + 2.5))
    target = continuous_response(observed, fit, (-.45, .45), .52)
    prior = sample_days * (.02 if heavy else .025)
    base = np.log((forecast_mass + prior * average) / (forecast_days + prior))
    confidence = .48 + .52 * fit.support[:, None, None, None]
    supported = np.clip(forecast_days / (sample_days * (.08 if heavy else .15)), .15, 1.)
    strength = .70 if heavy else .55
    maximum = .34 if heavy else .25
    return (strength * confidence * supported * (target - base)).clip(-maximum, maximum)


def rain_adjustments(observed: np.ndarray, projected: np.ndarray, fit: ClimateFit,
                     sample_days: np.ndarray, methods: set[str]) -> dict[str, RainAdjustment]:
    before, base = np.moveaxis(observed, -1, 0), np.moveaxis(projected, -1, 0)
    n_dry, n_wet = base[DRY_YESTERDAY], base[WET_YESTERDAY]
    weight = .50 + .50 * fit.support[:, None, None, None]
    observed_wet = before[DRY_WET] + before[WET_WET]
    base_wet = base[DRY_WET] + base[WET_WET]
    source_n = before[DRY_YESTERDAY] + before[WET_YESTERDAY]
    output = {}
    if {"wet-frequency", "persistence"} & methods:
        source_occurrence = empirical_rate(observed_wet, source_n)
        base_occurrence = base_wet / sample_days
        goal = climate_probability(source_occurrence, fit, "pr")
        loss = goal - base_occurrence
        density = ((base[DRY_HALF] + base[WET_HALF]) - (base[DRY_TWO] + base[WET_TWO])) / sample_days
        density /= np.float32(np.log(4.))
        shift = (.67 * weight * loss / np.maximum(density, .045)).clip(-.38, .38)
        if "wet-frequency" in methods:
            output["wet-frequency"] = RainAdjustment(shift, shift)
        if "persistence" in methods:
            previous_wet = n_wet / sample_days
            source_dry = conditional_rate(before[DRY_WET], before[DRY_YESTERDAY], source_occurrence)
            source_wet = conditional_rate(before[WET_WET], before[WET_YESTERDAY], source_occurrence)
            expected_dry = climate_probability(source_dry, fit, "pr")
            expected_wet = climate_probability(source_wet, fit, "pr")
            base_dry = conditional_rate(base[DRY_WET], n_dry, base_occurrence)
            base_wet_given_wet = conditional_rate(base[WET_WET], n_wet, base_occurrence)
            dry_deviation = expected_dry - base_dry
            wet_deviation = expected_wet - base_wet_given_wet
            mean_deviation = (1. - previous_wet) * dry_deviation + previous_wet * wet_deviation
            dry_density = (base[DRY_HALF] - base[DRY_TWO]) / np.maximum(n_dry, 1.) / np.float32(np.log(4.))
            wet_density = (base[WET_HALF] - base[WET_TWO]) / np.maximum(n_wet, 1.) / np.float32(np.log(4.))
            dry_support = (n_dry / (.20 * sample_days)).clip(0., 1.)
            wet_support = (n_wet / (.20 * sample_days)).clip(0., 1.)
            dry = shift + .52 * weight * dry_support * (dry_deviation - mean_deviation) / np.maximum(dry_density, .055)
            wet = shift + .52 * weight * wet_support * (wet_deviation - mean_deviation) / np.maximum(wet_density, .055)
            output["persistence"] = RainAdjustment(dry.clip(-.43, .43), wet.clip(-.43, .43))
    if "wet-intensity" in methods:
        change = intensity_offset(before[WET_MASS], observed_wet, base[WET_MASS], base_wet, sample_days, fit, False)
        output["wet-intensity"] = RainAdjustment(log_intensity=change)
    if "storm-excess" in methods:
        change = intensity_offset(before[HEAVY_EXCESS], before[HEAVY_COUNT], base[HEAVY_EXCESS],
                                  base[HEAVY_COUNT], sample_days, fit, True)
        output["storm-excess"] = RainAdjustment(log_intensity=change, heavy_only=True)
    return output


def fit_weather_changes(root: Path, training: tuple[str, ...], state: ClimateState, months: Months,
                        moments: dict[str, np.ndarray], members: int, latitude: np.ndarray,
                        longitude: np.ndarray, options: set[str]) -> dict[str, RainAdjustment | TemperatureAdjustment]:
    fit = climate_fit(state, training)
    shape = (len(state.projected), 12, len(latitude), len(longitude))
    sample_days = (months.day_counts * members).reshape(*shape[:2], 1, 1).astype(np.float32)
    adjustments = {}
    for name, accumulated in moments.items():
        source = load_moments(root, training, name, latitude, longitude, state.training_years)
        projected = accumulated.reshape(*shape, -1)
        if name == "pr":
            adjustments.update(rain_adjustments(source, projected, fit, sample_days, options))
            continue
        average = projected[..., MEAN] / members
        spread = np.sqrt(np.maximum(projected[..., VARIANCE] / members, .25))
        predicted_tail = projected[..., TAIL] / members
        source_center, source_tail = source[..., MEAN], source[..., TAIL]
        target_center = continuous_response(source_center, fit, (-1.5, 6.), .52)
        departure = continuous_response(source_tail - source_center, fit, (-.9, .9), .46)
        calibration = target_center + departure - predicted_tail
        confidence = .62 + .38 * fit.support[:, None, None, None]
        maximum = np.minimum(1.65, .94 * spread)
        shift = (.63 * confidence * calibration).clip(-maximum, maximum)
        mode = "cold-tail" if name == "tasmin" else "warm-tail"
        adjustments[mode] = TemperatureAdjustment(average, spread, shift)
    return adjustments


def apply_rain(field: np.ndarray, months: Months, occurrence: RainAdjustment | None,
               amount: RainAdjustment | None) -> np.ndarray:
    output = np.empty_like(field)
    spatial = field.shape[-2:]
    if occurrence:
        dry = occurrence.log_dry.reshape(-1, *spatial)
        wet = occurrence.log_wet.reshape(-1, *spatial)
    if amount:
        intensity = amount.log_intensity.reshape(-1, *spatial)
    spread = np.float32(np.log(4.))
    for first in range(0, field.shape[1], 730):
        stop = min(field.shape[1], first + 730)
        slots = months.daily_slots[first:stop]
        original = field[:, first:stop]
        original_mm = original * 86400.
        rain = original_mm.copy()
        if occurrence:
            earlier = np.empty_like(rain, dtype=bool)
            earlier[:, 0] = field[:, first - 1] * 86400. >= 1. if first else False
            earlier[:, 1:] = (field[:, first:stop - 1] * 86400.) >= 1.
            move = np.where(earlier, wet[slots], dry[slots])
            taper = np.maximum(1. - np.abs(np.log(np.maximum(rain, 1e-5))) / spread, 0.)
            rain *= np.exp(move * taper)
        if amount:
            change = intensity[slots]
            if amount.heavy_only:
                rain += np.maximum(rain - 10., 0.) * np.expm1(change)
            else:
                gate = np.clip(rain - 1., 0., 1.)
                rain *= np.exp(change * gate)
        adjusted = output[:, first:stop]
        np.divide(rain, 86400., out=adjusted)
        np.copyto(adjusted, original, where=rain == original_mm)
    return output


def apply_temperature(field: np.ndarray, reference: np.ndarray, months: Months,
                      adjustment: TemperatureAdjustment, cold: bool) -> np.ndarray:
    output = np.empty_like(field)
    spatial = field.shape[-2:]
    center = adjustment.center.reshape(-1, *spatial)
    spread = adjustment.spread.reshape(-1, *spatial)
    shift = adjustment.shift.reshape(-1, *spatial)
    direction = -1. if cold else 1.
    for first in range(0, field.shape[1], 730):
        part = slice(first, first + 730)
        slots = months.daily_slots[part]
        raw = field[:, part]
        tail = direction * (raw - center[slots]) / spread[slots]
        gate = np.clip((tail - .40) / 1.55, 0., 1.)
        output[:, part] = raw + gate * shift[slots]
    if cold:
        return np.minimum(output, reference, out=output)
    return np.maximum(output, reference, out=output)
