"""Keep the seasonal temperature bias while separately calibrating daily threshold crossings."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d

from rain_donors import HERE
from history_temperature import history_state
from night_targets import panel, smooth_response
from regional_temperature import ANCHORS, interpolate
from threshold_archive import CUTOFFS, MIDDLE, POINTS
from threshold_weather import CENTERED, CONSENSUS, alter, displacement, learn, observe, observed_frequencies, solve
from run_threshold_weather import ANCHOR_DAYS, bank, region_grid
from weather_statistics import FUTURE

PROTECTED = "protected-thresholds"
RECALIBRATED = "recalibrated-thresholds"
DAMPED = "damped-daytime"
MODES = (PROTECTED, RECALIBRATED, DAMPED)
HOT = "tasmax"
FREEZE, SUMMER = CUTOFFS[HOT]
WIDTH = np.float32(3.)


@dataclass(frozen=True)
class DailyBank:
    generate: object
    goals: object


def v14_bank(job, field, calendar_layout, months, blend, fast=True):
    tile = job.core
    regions = region_grid()[0][tile.latitude_slots[:, None], tile.longitude_slots]
    model = CONSENSUS if field == HOT else CENTERED
    goal = learn(tile, regions, field)
    original = bank(job, field, calendar_layout, months, blend, fast_daylight=field == HOT and fast)
    members = tile.options[0].members
    total = None
    for first in range(0, members, tile.batch):
        weather, _ = original(first, ANCHOR_DAYS)
        counts = observe(weather, field)
        total = counts if total is None else total + counts
    adjustment = solve(tile, goal, total / members, (model,))[model]

    def generate(first, dates):
        temperatures, mean = original(first, dates)
        return alter(temperatures, mean, adjustment, blend, dates, field), mean

    return DailyBank(generate, goal)


def low_warming_weight(tile):
    """Estimate whether the prescribed climate change is large relative to natural annual variability."""
    weather = history_state(tile.root)
    # The historical state is already smoothed across three years. The small fixed
    # floors keep the transition identifiable when that record has little variation.
    fluctuations = weather - gaussian_filter1d(weather, 7., mode="nearest")
    background = float(np.std(fluctuations))
    lower = max(.25, 2.0 * background)
    upper = lower + .45
    spread = float(np.std(tile.state.projected[1:-1]))
    weight = min(1., max(0., (upper - spread) / (upper - lower)))
    return float(weight ** 2 * (3. - 2. * weight))


def local_probabilities(tile, regions):
    """Estimate threshold frequencies from years with comparable warming."""
    _, _, climate, year = panel(tile, regions)
    projected = tile.state.projected[ANCHORS]
    temperatures = climate[None] - projected[:, None]
    same_period = year[None] - FUTURE[ANCHORS, None]
    archived = year < FUTURE[0]
    years = np.where(archived[None], 110., 50.)
    weighted = np.exp(-.5 * ((temperatures / .36) ** 2 + (same_period / years) ** 2))
    weighted *= np.where(archived, .90, 1.)[None]
    weighted /= weighted.sum(axis=1, keepdims=True)
    observed = observed_frequencies(tile, HOT)[..., MIDDLE].astype(np.float64)
    level = np.einsum("at,tmck->amck", weighted, observed, optimize=False)
    origin = np.sum(weighted * climate[None], axis=1)
    anomaly = climate[None] - origin[:, None]
    slope = np.einsum("at,tmck->amck", weighted * anomaly, observed, optimize=False)
    slope /= (np.sum(weighted * anomaly ** 2, axis=1) + .24 ** 2)[:, None, None, None]
    corrected = level + (projected - origin)[:, None, None, None] * slope.clip(-.2, .35)
    if not np.isfinite(corrected).all():
        raise ValueError("The historical threshold probabilities are not finite")
    return corrected.clip(0., 1.)


def refit(tile, daily, mode, members):
    regions = region_grid()[0][tile.latitude_slots[:, None], tile.longitude_slots]
    goals = daily.goals
    counts = None
    for first in range(0, members, tile.batch):
        maximum, _ = daily.generate(first, ANCHOR_DAYS)
        cdf = observe(maximum, HOT)
        counts = cdf if counts is None else counts + cdf
    counts /= members
    before = counts[..., MIDDLE]
    local = local_probabilities(tile, regions) - before
    transported = goals.transported - before
    regressed = goals.direct - before
    agree = (local * transported > 0.) & (local * regressed > 0.)
    bound = np.minimum(np.minimum(abs(local), abs(transported)), abs(regressed))
    credible = np.where(agree, np.copysign(bound, local), 0.)
    shrink = .65 + .35 * goals.support[:, None, None, None]
    desired = {
        RECALIBRATED: before + .87 * shrink * credible,
        DAMPED: before + shrink * (.45 * local + .40 * transported + .15 * regressed),
    }
    fitted = {}
    rows = np.ascontiguousarray(counts.reshape(-1, POINTS))
    for name in mode:
        if name == PROTECTED:
            proposed = np.zeros_like(interpolate(before), dtype=np.float32)
        else:
            target = np.ascontiguousarray(desired[name].clip(0., 1.).ravel())
            sample = (.84 * displacement(rows, target)).reshape(before.shape).clip(-.56, .56)
            proposed = .60 * smooth_response(tile, sample, goals.support, .32) + .40 * interpolate(sample)
        fitted[name] = np.ascontiguousarray(proposed.reshape(86 * 12, -1, 2), dtype=np.float32)
    return fitted


@njit(cache=True)
def adapt(raw, mean, offset, coefficients, lower, upper, fraction, confidence):
    result = np.empty_like(raw)
    for member in range(raw.shape[0]):
        for day in range(raw.shape[1]):
            left, right, span = lower[day], upper[day], fraction[day]
            for cell in range(raw.shape[2]):
                base = raw[member, day, cell]
                amount = offset[day, cell]
                correction = amount
                for i, cutoff in enumerate((FREEZE, SUMMER)):
                    proximity = max(0., 1. - abs(base - cutoff) / WIDTH)
                    if proximity > 0.:
                        extra = coefficients[left, cell, i] + span * (
                            coefficients[right, cell, i] - coefficients[left, cell, i]
                        )
                        correction += confidence * (extra - amount) * proximity
                result[member, day, cell] = max(base + correction, mean[member, day, cell])
    return result


def choose_maximum(original, mean, month_offset, fit, blend, dates, weight, method):
    shape = original.shape
    groups = (shape[0], shape[1], shape[2] * shape[3])
    # Stabilizing influences on daily extremes in a weakly changing climate also
    # call for a smaller daytime location shift away from the two thresholds.
    effective = month_offset.reshape(shape[1], -1)
    if method == DAMPED:
        effective = effective * (1. - .63 * weight)
    return adapt(original.reshape(groups), mean.reshape(groups), effective, fit,
                 blend.lower[dates], blend.upper[dates], blend.fraction[dates], weight).reshape(shape)
