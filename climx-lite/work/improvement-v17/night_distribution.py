"""Learn conditional daily minimum-temperature distributions from the official training weather."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d

from day_thresholds_v15 import low_warming_weight
from joint_temperature import climate_weights
from night_pathway import CROSSINGS, EXTENSIONS, PATHWAY, ROBUST, SHAPE, SPELLS, SUPPORTED, learn_pathway
from night_cold_archive import CACHE as MINIMUM
from night_evolution import COMBINED, EVOLUTION, INDEPENDENT, LAGGED, RETAINED, center_response, monthly_floor
from night_targets import probability, smooth_response
from quantile_weather import training_data
from regional_temperature import ANCHORS, START_MONTHS, interpolate
from threshold_archive import CACHE as THRESHOLDS, CUTOFFS, MIDDLE, POINTS
from threshold_weather import displacement, observe
from weather_quantiles import CENTRAL, HISTORY, NATIVE_STAGE, QUANTILES, year_blocks
from weather_statistics import BASE, CACHE as WEATHER, FUTURE, MEAN, PAST

FIELD = "tasmin"
QUANTILE = "seasonal-quantiles"
JOINT = "quantiles-thresholds-cold-tail"
LONG_TERM = "long-term-distribution"
AEROSOL = "aerosol-conditioned-distribution"
CONSERVATIVE = "conservative-distribution"
MODES = (QUANTILE, JOINT, LONG_TERM, AEROSOL, CONSERVATIVE, *EXTENSIONS, *EVOLUTION)
COLDSIDE = 2
FREEZE, WARM = CUTOFFS[FIELD]
SEASONS = (np.arange(12) + 1) % 12 // 3
AEROSOLS = NATIVE_STAGE.parent / "regional-aerosols-v9"


@dataclass(frozen=True)
class Learned:
    quantiles: np.ndarray
    climatology: np.ndarray
    forced: np.ndarray
    pathway: np.ndarray
    probabilities: np.ndarray
    support: np.ndarray


@dataclass(frozen=True)
class Observed:
    values: np.ndarray
    monthly_thresholds: np.ndarray
    climate: np.ndarray
    years: np.ndarray
    historical: np.ndarray
    periods: dict


@dataclass(frozen=True)
class Shift:
    temperatures: np.ndarray
    quantile_delta: np.ndarray
    threshold_delta: np.ndarray
    cold_delta: np.ndarray
    guard_thresholds: bool
    stationary_delta: np.ndarray | None


def metadata_path(tile, case):
    from weather_quantiles import CACHE

    return CACHE / ("sample" if tile.validation else "native") / case / "tasmin.json"


def observed(tile):
    if tile.target in tile.training or tile.state.holdout_observed is not None:
        raise ValueError("The minimum-temperature model needs a clean training split")
    quantiles, climate, dates, old = training_data(tile, FIELD, "sample" if tile.validation else "native")
    counts = len(tile.latitude_slots) * len(tile.longitude_slots)
    rows, cols = tile.latitude_slots, tile.longitude_slots
    ordered = (*tile.training, HISTORY)
    monthly, minima, events, periods = [], [], [], {}
    for case in ordered:
        archive = WEATHER / case / "local.npy"
        annual = PAST if case == HISTORY else FUTURE
        groups = [np.asarray(block, dtype=int) - annual[0] for block in year_blocks(annual)]
        periods[case] = groups
        mean = np.load(archive, mmap_mode="r")[..., MEAN][:, :, rows[:, None], cols].reshape(
            len(annual), 12, counts
        )
        minimum = np.load(MINIMUM / case / "minimum.npy", mmap_mode="r")[:, :, rows[:, None], cols].reshape(
            len(annual), 12, counts
        )
        archive = np.load(THRESHOLDS / case / "tasmin.npy", mmap_mode="r")
        bins = archive[..., MIDDLE][:, :, rows[:, None], cols]
        month_days = np.diff(np.r_[START_MONTHS[:12], 365]).astype(np.float32)
        days = np.broadcast_to(month_days, (len(annual), 12)).copy()
        days[-1, -1] -= 1
        bins = bins.reshape(len(annual), 12, counts, 2)
        monthly.extend(np.mean(mean[ids], axis=0) + BASE for ids in groups)
        minima.extend(np.mean(minimum[ids], axis=0) + BASE for ids in groups)
        events.extend(
            bins[ids].sum(axis=0, dtype=np.float32) / days[ids].sum(axis=0)[:, None, None] for ids in groups
        )
    quantiles = quantiles.reshape(len(climate), 12, counts, len(QUANTILES))
    values = np.concatenate((quantiles, np.stack(monthly)[..., None], np.stack(minima)[..., None]), axis=-1)
    return Observed(values, np.stack(events), climate, dates, old, periods)


def residual_aerosols(tile, panel, residual, projected, regions):
    """Estimate local responses to aerosols after accounting for global warming."""
    past = panel.historical
    climate = panel.climate[~past].astype(np.float64)
    region_ids = regions.ravel()
    source = []
    for case in tile.training:
        values = np.load(AEROSOLS / case / "seasonal.npy", allow_pickle=False)[:, SEASONS][:, :, region_ids]
        source.extend(values[ids].mean(axis=0, dtype=np.float64) for ids in panel.periods[case])
    target = np.load(AEROSOLS / tile.target / "seasonal.npy", allow_pickle=False)[ANCHORS][:, SEASONS][
        :, :, region_ids
    ]
    source = np.stack(source)
    floor = np.maximum(np.median(source, axis=0) * 0.15, 0.01)
    training = np.log1p(source / floor)
    target = np.log1p(target / floor)
    center = training.mean(axis=0)
    x = climate - climate.mean()
    slope = np.einsum("t,tmcf->mcf", x, training - center, optimize=False) / (x @ x + 0.18)
    features = training - center - x[:, None, None, None] * slope
    standard = np.maximum(np.std(features, axis=0), 0.12)
    features /= standard
    design = (target - center - (projected - climate.mean())[:, None, None, None] * slope) / standard
    cov = np.einsum("ymci,ymcj->mcij", features, features, optimize=False) / len(features)
    cov += np.eye(features.shape[-1]) * 0.70
    rhs = np.einsum("ymci,ymcq->mciq", features, residual[~past], optimize=False) / len(features)
    coef = np.linalg.solve(cov, rhs)
    anomaly = np.einsum("amci,mciq->amcq", design.clip(-2.0, 2.0), coef, optimize=False)
    return gaussian_filter1d(anomaly.clip(-0.75, 0.75).astype(np.float32), 0.52, axis=1, mode="wrap")


def learn(tile, regions, modes):
    panel = observed(tile)
    climate = panel.climate.astype(np.float32)
    projected = tile.state.projected[ANCHORS].astype(np.float32)
    weights, _ = climate_weights(climate, panel.years, panel.historical, projected, FUTURE[ANCHORS])
    distance = np.abs(weights @ climate - projected)
    effective = 1.0 / np.square(weights).sum(axis=1)
    support = (np.exp(-0.5 * (distance / 0.57) ** 2) * np.clip(effective / 8.0, 0.34, 1.0)).astype(np.float32)
    prior = np.where(panel.historical, 0.90 * np.exp2((panel.years - 2014.0) / 36.0), 1.0).astype(np.float32)
    prior /= prior.sum()
    origin = float(prior @ climate)
    centered = climate - origin
    location = np.einsum("y,ymcq->mcq", prior, panel.values, optimize=False)
    deviations = panel.values - location
    gradient = np.einsum("y,ymcq->mcq", prior * centered, deviations, optimize=False) / (
        float((prior * centered) @ centered) + 0.22**2
    )
    central = gradient[..., CENTRAL, None]
    gradient = central.clip(-1.2, 7.0) + (gradient - central).clip(-2.0, 2.0)
    gradient = gaussian_filter1d(gradient, 0.49, axis=0, mode="wrap")
    baseline = location + (projected - origin)[:, None, None, None] * gradient
    residual = deviations - centered[:, None, None, None] * gradient
    nearest = np.einsum("ay,ymcq->amcq", weights, residual, optimize=False)
    residual_curve = gaussian_filter1d(nearest, 0.43, axis=1, mode="wrap")
    estimates = baseline + (0.59 + 0.23 * support)[:, None, None, None] * residual_curve
    forced = (
        estimates + 0.58 * residual_aerosols(tile, panel, residual, projected, regions)
        if AEROSOL in modes
        else estimates
    )
    stable = baseline + 0.33 * residual_curve
    pathway = (
        learn_pathway(tile, panel, weights, residual, estimates, stable, prior)
        if any(
            name in (PATHWAY, SHAPE, SUPPORTED, ROBUST, CROSSINGS, LAGGED, INDEPENDENT, COMBINED)
            for name in modes
        )
        else estimates
    )
    frequencies = []
    for index in range(2):
        points = panel.monthly_thresholds[..., index]
        likely, prediction = probability(points, centered, projected - origin, prior)
        monthly = likely + 0.62 * np.einsum("ay,ymc->amc", weights, points - prediction, optimize=False)
        frequencies.append(monthly.clip(0.0, 1.0))
    return Learned(estimates, stable, forced, pathway, np.stack(frequencies, axis=-1), support)


def measured(raw):
    """Measure pooled daily percentiles and per-realization cold tails at the climate anchors."""
    member, _, height, width = raw.shape
    sample = raw.reshape(member, raw.shape[1], height * width)
    features = []
    for start, end in zip(START_MONTHS, np.r_[START_MONTHS[1:], sample.shape[1]], strict=True):
        days = sample[:, start:end]
        pooled = days.reshape(-1, height * width)
        curve = np.quantile(pooled, QUANTILES, axis=0).T.astype(np.float32)
        mean = pooled.mean(axis=0, dtype=np.float64).astype(np.float32)
        minimum = days.min(axis=1).mean(axis=0, dtype=np.float64).astype(np.float32)
        features.append(np.column_stack((curve, mean, minimum)))
    shape = (len(ANCHORS), 12, height * width, len(QUANTILES) + 2)
    return np.stack(features).reshape(shape), observe(raw, FIELD) / member


@njit(cache=True, inline="always")
def velocity(curve, changes, temp):
    first, last = 0, len(curve) - 1
    while last - first > 1:
        mid = (first + last) // 2
        if temp < curve[mid]:
            last = mid
        else:
            first = mid
    width = max(curve[last] - curve[first], 0.04)
    part = min(1.0, max(0.0, (temp - curve[first]) / width))
    return changes[first] + part * (changes[last] - changes[first])


@njit(cache=True)
def shift_at_cutoffs(curves, changes):
    result = np.empty((*curves.shape[:-1], 2), dtype=np.float32)
    for year in range(curves.shape[0]):
        for month in range(curves.shape[1]):
            for cell in range(curves.shape[2]):
                curve = curves[year, month, cell]
                offsets = changes[year, month, cell]
                result[year, month, cell, 0] = velocity(curve, offsets, FREEZE)
                result[year, month, cell, 1] = velocity(curve, offsets, WARM)
    return result


def bounded_shape(knots, values):
    limited = np.array(values, dtype=np.float32, copy=True)
    for i in range(1, limited.shape[-1]):
        interval = np.maximum(knots[..., i] - knots[..., i - 1], 0.04)
        previous = limited[..., i - 1]
        limited[..., i] = previous + (limited[..., i] - previous).clip(-0.46 * interval, 0.58 * interval)
    return limited.clip(-1.30, 1.30)


def refit(tile, truth, current, histogram, independent, modes):
    probabilities = histogram[..., MIDDLE]
    consensus = 0.51 * truth.probabilities + 0.34 * independent.transported + 0.15 * independent.direct
    specified = (
        (
            0.80
            * displacement(
                np.ascontiguousarray(histogram.reshape(-1, POINTS)), np.ascontiguousarray(consensus.ravel())
            )
        )
        .reshape(probabilities.shape)
        .clip(-1.12, 1.12)
    )
    shape = current[..., : len(QUANTILES)]
    target = {
        QUANTILE: truth.quantiles,
        JOINT: truth.quantiles,
        LONG_TERM: truth.climatology,
        AEROSOL: truth.forced,
        CONSERVATIVE: 0.58 * truth.climatology + 0.42 * truth.quantiles,
        PATHWAY: truth.pathway,
        SHAPE: truth.pathway,
        SUPPORTED: truth.pathway,
        ROBUST: truth.pathway,
        CROSSINGS: truth.pathway,
        SPELLS: truth.quantiles,
        RETAINED: truth.quantiles,
        LAGGED: truth.pathway,
        INDEPENDENT: truth.pathway,
        COMBINED: truth.pathway,
    }
    recipes = {
        QUANTILE: (0.77, 0.0, 0.62, 0.18),
        JOINT: (0.70, 0.80, 0.81, 0.19),
        LONG_TERM: (0.84, 0.60, 0.76, 0.06),
        AEROSOL: (0.72, 0.73, 0.80, 0.16),
        CONSERVATIVE: (0.46, 0.58, 0.57, 0.06),
        PATHWAY: (0.74, 0.46, 0.76, 0.13),
        SHAPE: (0.80, 0.00, 0.75, 0.12),
        SUPPORTED: (0.83, 0.45, 0.81, 0.15),
        ROBUST: (0.72, 0.70, 0.73, 0.09),
        CROSSINGS: (0.28, 0.79, 0.71, 0.08),
        SPELLS: (0.88, 0.00, 0.62, 0.18),
        RETAINED: (0.91, 0.03, 0.80, 0.52),
        LAGGED: (0.83, 0.38, 0.79, 0.48),
        INDEPENDENT: (0.89, 0.31, 0.82, 0.59),
        COMBINED: (0.87, 0.31, 0.81, 0.58),
    }
    relative_location = {
        PATHWAY: 0.70,
        SHAPE: 1.00,
        SUPPORTED: 0.20,
        ROBUST: 0.70,
        CROSSINGS: 0.96,
        LAGGED: 0.46,
        INDEPENDENT: 0.78,
        COMBINED: 0.78,
    }
    uncertainty = low_warming_weight(tile) if SUPPORTED in modes else 0.0
    probability_agreement = (
        (truth.probabilities - probabilities) * (independent.transported - probabilities) > 0.0
    ) & ((truth.probabilities - probabilities) * (independent.direct - probabilities) > 0.0)
    results = {}
    forecast_knots = np.ascontiguousarray(interpolate(shape), dtype=np.float32)
    for name in modes:
        strength, event_power, cold_power, anchor_mix = recipes[name]
        fitted = target[name] - current
        center = fitted[..., -2:]
        quantiles = fitted[..., : len(QUANTILES)]
        quantiles = 0.78 * quantiles + 0.22 * center[..., :1]
        relative = relative_location.get(name, 0.0)
        quantiles = quantiles - relative * center[..., :1]
        if name == ROBUST:
            prior = truth.climatology - current
            prior_shape = 0.78 * prior[..., : len(QUANTILES)] - 0.48 * prior[..., -2:-1]
            agree = quantiles * prior_shape > 0.0
            evidence = np.copysign(np.minimum(abs(quantiles), abs(prior_shape)), quantiles)
            quantiles = np.where(agree, evidence, 0.20 * quantiles)
        raw = strength * quantiles.clip(-1.65, 1.65)
        at_cutoff = shift_at_cutoffs(shape, raw)
        crossing = (event_power * (specified - at_cutoff)).clip(-0.78, 0.78)
        if name in (PATHWAY, SHAPE, SUPPORTED, ROBUST, CROSSINGS, *EVOLUTION):
            # Shrink the movement of fixed thresholds when independent climate fits disagree.
            crossing *= np.where(probability_agreement, 1.0, 0.20)
        cold_target = cold_power * (center[..., 1] - relative * center[..., 0])
        cold_season = np.exp(
            -0.5 * ((target[name][..., -1] - target[name][..., -1].min(axis=1, keepdims=True)) / 7.0) ** 2
        )
        cold_spread = (cold_target - raw[..., 0]).clip(-1.02, 1.02) * (0.33 + 0.67 * cold_season)
        fields = []
        for values in (raw, crossing, cold_spread[..., None]):
            drift = 0.98 if name in (QUANTILE, AEROSOL, SPELLS, PATHWAY, *EVOLUTION) else 0.59
            fixed = smooth_response(tile, values, truth.support, drift)
            fields.append(
                np.ascontiguousarray(
                    (1.0 - anchor_mix) * fixed + anchor_mix * interpolate(values), dtype=np.float32
                )
            )
        if name == SUPPORTED:
            fields = [
                np.ascontiguousarray(values * (1.0 - uncertainty), dtype=np.float32) for values in fields
            ]
        stationary = None
        if name == COMBINED:
            # Calibrate persistent cold spells in the central distribution while keeping the
            # dynamic model's fixed-threshold crossings and deepest monthly minima.
            observed_shape = truth.quantiles - current
            signal = 0.76 * observed_shape[..., : len(QUANTILES)] + 0.24 * observed_shape[..., -2:-1]
            mean_shape = 0.84 * np.average(signal.clip(-1.55, 1.55), axis=0, weights=0.3 + truth.support)
            stationary = bounded_shape(forecast_knots, np.broadcast_to(mean_shape, forecast_knots.shape))
        if name in EVOLUTION:
            warm_side = np.maximum(0.0, 1.0 - abs(forecast_knots - WARM) / 6.0)
            suppress = (warm_side, np.array([0.0, 1.0], dtype=np.float32), None)
            coherent = name in (INDEPENDENT, COMBINED)
            fields = [
                np.ascontiguousarray(
                    center_response(item, suppress[i] if coherent else None), dtype=np.float32
                )
                for i, item in enumerate(fields)
            ]
        fields[0] = bounded_shape(forecast_knots, fields[0])
        if not all(np.isfinite(item).all() for item in fields):
            raise ValueError("The fitted minimum-temperature response is not finite")

        def flatten(values):
            return np.ascontiguousarray(
                values.reshape(len(FUTURE) * 12, -1, values.shape[-1]), dtype=np.float32
            )

        results[name] = Shift(
            flatten(forecast_knots),
            *(flatten(item) for item in fields),
            name == SPELLS,
            None if stationary is None else flatten(stationary),
        )
    return results


@njit(cache=True, inline="always")
def blend_value(a, b, fraction):
    return a + fraction * (b - a)


@njit(cache=True)
def adjust_daily(
    weather,
    average,
    knots,
    delta,
    crossing,
    cold,
    earlier,
    later,
    fraction,
    guard_thresholds,
    floors,
    month_index,
):
    updated = np.empty_like(weather)
    for member in range(weather.shape[0]):
        for day in range(weather.shape[1]):
            left, right, f = earlier[day], later[day], fraction[day]
            for cell in range(weather.shape[2]):
                temp = weather[member, day, cell]
                lo, hi = 0, knots.shape[-1] - 1
                while hi - lo > 1:
                    pivot = (lo + hi) // 2
                    edge = blend_value(knots[left, cell, pivot], knots[right, cell, pivot], f)
                    if temp < edge:
                        hi = pivot
                    else:
                        lo = pivot
                first = blend_value(knots[left, cell, lo], knots[right, cell, lo], f)
                last = blend_value(knots[left, cell, hi], knots[right, cell, hi], f)
                residual = blend_value(delta[left, cell, lo], delta[right, cell, lo], f)
                upper = blend_value(delta[left, cell, hi], delta[right, cell, hi], f)
                location = min(1.0, max(0.0, (temp - first) / max(last - first, 0.04)))
                shift = blend_value(residual, upper, location)
                freezing = max(0.0, 1.0 - abs(temp - FREEZE) / 3.7)
                nighttime = max(0.0, 1.0 - abs(temp - WARM) / 3.7)
                if freezing > 0.0:
                    shift += freezing * blend_value(crossing[left, cell, 0], crossing[right, cell, 0], f)
                if nighttime > 0.0:
                    shift += nighttime * blend_value(crossing[left, cell, 1], crossing[right, cell, 1], f)
                pivot = blend_value(knots[left, cell, COLDSIDE], knots[right, cell, COLDSIDE], f)
                floor = blend_value(knots[left, cell, 0], knots[right, cell, 0], f)
                if temp < pivot:
                    reach = min(1.0, (pivot - temp) / max(pivot - floor, 0.8))
                    shift += reach * blend_value(cold[left, cell, 0], cold[right, cell, 0], f)
                if guard_thresholds:
                    shoulder = blend_value(knots[left, cell, 4], knots[right, cell, 4], f)
                    shift *= min(1.0, max(0.0, (temp - pivot) / max(shoulder - pivot, 0.65)))
                    distance = max(0.0, min(abs(temp - FREEZE), abs(temp - WARM)) - 0.0001)
                    shift = min(distance, max(-distance, shift))
                    lower_bound = floors[member, month_index[day], cell]
                    shift = 0.0 if temp <= lower_bound else max(lower_bound - temp, shift)
                updated[member, day, cell] = min(
                    average[member, day, cell], temp + min(1.85, max(-1.85, shift))
                )
    return updated


def apply(original, average, fit, blend, dates):
    shape = original.shape
    layout = (*shape[:2], shape[2] * shape[3])
    raw = original.reshape(layout)
    mean = average.reshape(layout)
    phases = (blend.lower[dates], blend.upper[dates], blend.fraction[dates])
    floor, month = monthly_floor(raw, dates, fit.guard_thresholds)
    adjusted = adjust_daily(
        raw,
        mean,
        fit.temperatures,
        fit.quantile_delta,
        fit.threshold_delta,
        fit.cold_delta,
        *phases,
        fit.guard_thresholds,
        floor,
        month,
    )
    if fit.stationary_delta is not None:
        floor, month = monthly_floor(adjusted, dates, True)
        adjusted = adjust_daily(
            adjusted,
            mean,
            fit.temperatures,
            fit.stationary_delta,
            np.zeros_like(fit.threshold_delta),
            np.zeros_like(fit.cold_delta),
            *phases,
            True,
            floor,
            month,
        )
    return adjusted.reshape(shape)
