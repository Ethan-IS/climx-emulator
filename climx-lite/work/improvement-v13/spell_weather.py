"""Generate wet and dry spells recursively with analog-conditioned daily rainfall."""
from __future__ import annotations

from dataclasses import dataclass
import sys

import numpy as np
from numba import njit

from quantile_weather import MONTHS, donor_curves, fit_curves, interpolate
from weather_quantiles import HISTORY, MM_PER_DAY, QUANTILES, RAIN_SCALE, WORK
sys.path.insert(0, str(WORK / "improvement-v12"))
from calibrate_daily import climate_fit
from calibrate_spells import wet_rate
from model_v3 import daily_arrays
from prepare_v7 import region_grid
from rain_inputs import CACHE
from rain_spells import REGIMES, RUN_BINS, STAY, TRIAL, regime, summarize
from recent_rain import historical_prior, history_weights, project
from seasonal_rain import staged

LABEL = "stateful-rain"
WET_LOG = np.log1p(1. / RAIN_SCALE)
WET_FLUX = np.float32(1.0000001 / MM_PER_DAY)
DRY_FLUX = np.float32(.9999999 / MM_PER_DAY)


def wet_transition(counts, prior_days):
    trials = counts[..., TRIAL:TRIAL + REGIMES]
    stay = counts[..., STAY:STAY + REGIMES]
    hits = np.concatenate((trials[..., :RUN_BINS] - stay[..., :RUN_BINS], stay[..., RUN_BINS:]), axis=-1)
    base = wet_rate(counts)[..., None]
    rates = []
    for keys in (slice(None, RUN_BINS), slice(RUN_BINS, None)):
        total = trials[..., keys].sum(axis=-1, keepdims=True)
        center = (hits[..., keys].sum(axis=-1, keepdims=True) + prior_days * base) / (total + prior_days)
        rates.append((hits[..., keys] + prior_days * center) / (trials[..., keys] + prior_days))
    return np.concatenate(rates, axis=-1).clip(.0001, .9999)


def forced_transition(tile):
    local, regional = zip(*(staged(tile, case, "monthly") for case in tile.training), strict=True)
    local, regional = np.concatenate(local), np.concatenate(regional)
    learning = climate_fit(tile.state, tile.training)
    weights = .78 * learning.kernel + .22 / len(local)
    projected = project(weights, local)
    pooled = project(weights, regional)
    old_local, old_region = staged(tile, HISTORY, "monthly")
    climate = np.load(CACHE / HISTORY / "climate.npy")
    history, share = history_weights(climate, tile.state.projected)
    updated = historical_prior(projected, old_local, history, share)
    pooled = historical_prior(pooled, old_region, history, share)
    forecast = wet_transition(updated, .35)
    local_center = wet_transition(local.mean(axis=0), .35)
    area = wet_transition(pooled, .35)
    area_center = wet_transition(regional.mean(axis=0), .35)
    zones = region_grid()[0][tile.latitude_slots[:, None], tile.longitude_slots]
    change = (area - area_center)[:, :, zones]
    forecast += .24 * (change - (forecast - local_center))
    return forecast.clip(.0001, .9999).reshape(86 * 12, -1, REGIMES)


@njit(cache=True, inline="always")
def rank(log_rain, left, right, fraction):
    lower, upper = 0, len(QUANTILES) - 1
    while upper - lower > 1:
        center = (lower + upper) // 2
        if log_rain <= interpolate(left[center], right[center], fraction):
            upper = center
        else:
            lower = center
    start = interpolate(left[lower], right[lower], fraction)
    end = interpolate(left[upper], right[upper], fraction)
    position = min(1., max(0., (log_rain - start) / max(end - start, 1.e-7)))
    return interpolate(QUANTILES[lower], QUANTILES[upper], position)


@njit(cache=True, inline="always")
def quantile(position, left, right, fraction):
    lower, upper = 0, len(QUANTILES) - 1
    while upper - lower > 1:
        center = (lower + upper) // 2
        if position <= QUANTILES[center]:
            upper = center
        else:
            lower = center
    start = interpolate(left[lower], right[lower], fraction)
    end = interpolate(left[upper], right[upper], fraction)
    weight = min(1., max(0., (position - QUANTILES[lower]) / (QUANTILES[upper] - QUANTILES[lower])))
    return interpolate(start, end, weight)


@njit(cache=True)
def cutoff(curves):
    result = np.empty(curves.shape[:2], dtype=np.float32)
    for cell in range(curves.shape[0]):
        for month in range(curves.shape[1]):
            result[cell, month] = rank(WET_LOG, curves[cell, month], curves[cell, month], 0.)
    return result


@njit(cache=True)
def generate(raw, source_q, target_q, source_cut, target_cut, source_p, target_p,
             lower, upper, fractions, initial_rain, initialized):
    output = np.empty_like(raw)
    for member in range(raw.shape[0]):
        for cell in range(raw.shape[1]):
            source_run, target_run = 0, 0
            source_wet, target_wet = False, False
            for day in range(raw.shape[2]):
                left, right, blend = lower[day], upper[day], fractions[day]
                a, b = left % 12, right % 12
                value = raw[member, cell, day]
                log_rain = np.log1p(max(value, 0.) * MM_PER_DAY / RAIN_SCALE)
                wet = value * MM_PER_DAY >= 1.
                if day < initialized.shape[-1] and initialized[member, cell, day]:
                    changed = initial_rain[member, cell, day]
                else:
                    before = regime(source_wet, max(source_run, 1))
                    after = regime(target_wet, max(target_run, 1))
                    observed = interpolate(source_p[cell, a, before], source_p[cell, b, before], blend)
                    predicted = interpolate(target_p[cell, left, after], target_p[cell, right, after], blend)
                    left_curve, right_curve = source_q[cell, a], source_q[cell, b]
                    low = rank(log_rain, left_curve, right_curve, blend)
                    split = interpolate(source_cut[cell, a], source_cut[cell, b], blend)
                    if wet:
                        within = max(0., min(1., (low - split) / (1. - split)))
                        innovation = 1. - observed + observed * within
                    else:
                        within = min(1., low / split)
                        innovation = (1. - observed) * within
                    switch = 1. - predicted
                    cutoff_rank = interpolate(target_cut[cell, left], target_cut[cell, right], blend)
                    if innovation >= switch:
                        probability = cutoff_rank + (1. - cutoff_rank) * ((innovation - switch) / predicted)
                        new_log = quantile(probability, target_q[cell, left], target_q[cell, right], blend)
                        top = interpolate(left_curve[-1], right_curve[-1], blend)
                        new_log += max(0., log_rain - top)
                        changed = max(np.expm1(new_log) * RAIN_SCALE / MM_PER_DAY, WET_FLUX)
                    else:
                        probability = cutoff_rank * innovation / switch
                        new_log = quantile(probability, target_q[cell, left], target_q[cell, right], blend)
                        changed = min(np.expm1(max(0., new_log)) * RAIN_SCALE / MM_PER_DAY, DRY_FLUX)
                output[member, cell, day] = changed
                new_wet = changed >= WET_FLUX
                if day < initialized.shape[-1] and initialized[member, cell, day]:
                    new_wet = changed * MM_PER_DAY >= 1.
                source_run = source_run + 1 if wet == source_wet else 1
                target_run = target_run + 1 if new_wet == target_wet else 1
                source_wet, target_wet = wet, new_wet
    return output


@dataclass(frozen=True)
class RainFit:
    analog: np.ndarray
    source_q: np.ndarray
    target_q: np.ndarray
    source_cut: np.ndarray
    target_cut: np.ndarray
    source_p: np.ndarray
    target_p: np.ndarray


def fit(tile):
    plan = tile.plans[tile.options[0].name]
    if tile.target in tile.training or tile.state.holdout_observed is not None or any(
            case not in tile.training for case, _ in plan.entries):
        raise ValueError("Held-out weather cannot enter the precipitation generator")
    analog = daily_arrays(tile.root, plan, "pr", tile.latitude_slots, tile.longitude_slots)
    source_q = np.ascontiguousarray(donor_curves(analog, "pr").transpose(1, 0, 2))
    target_q = np.ascontiguousarray(fit_curves(tile, "pr").transpose(1, 0, 2))
    source = summarize(analog, MONTHS, 12) / len(analog)
    transition = wet_transition(source, .35).reshape(12, -1, REGIMES)
    source_p = np.ascontiguousarray(transition.transpose(1, 0, 2))
    target_p = np.ascontiguousarray(forced_transition(tile).transpose(1, 0, 2))
    return RainFit(analog, source_q, target_q, cutoff(source_q), cutoff(target_q), source_p, target_p)


def by_cell(values):
    return np.ascontiguousarray(values.reshape(*values.shape[:2], -1).transpose(0, 2, 1))


def forecast(tile, model, layout, blend, first, initial_rain, initialized):
    yearly, daily, _ = layout
    plan = tile.plans[tile.options[0].name]
    assignments = plan.assignments[yearly, first:first + tile.batch].T
    raw = model.analog[assignments, daily[None, :]]
    output = generate(by_cell(raw), model.source_q, model.target_q, model.source_cut, model.target_cut,
                      model.source_p, model.target_p, blend.lower, blend.upper, blend.fraction,
                      by_cell(initial_rain), by_cell(initialized))
    result = np.ascontiguousarray(output.transpose(0, 2, 1)).reshape(raw.shape)
    if not np.isfinite(result).all() or np.any(result < 0.):
        raise ValueError(f"Invalid daily precipitation at native row {tile.first_row}")
    return result
