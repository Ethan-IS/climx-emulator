"""Fit recent-history and smoothly varying daily rain adjustments."""
from __future__ import annotations

import numpy as np
from numba import njit

from rain_inputs import CACHE, HISTORY
from recent_rain import historical_prior, history_weights, project, target_fields
from calibrate_daily import climate_fit
from calibrate_spells import Targets, fit_adjustment, wet_rate
from prepare_v7 import CACHE as SEASONAL_CACHE, region_grid
from rain_spells import HIGH, LOW, MM_PER_DAY, advance_rolling, amount, initial_rolling, regime
from temperature_check import MonthBlend

RECENT = "recent-history"
CALENDAR = "wet-season"
MODES = (RECENT, CALENDAR)


def staged(tile, case, kind):
    if kind == "seasonal" and case != HISTORY:
        directory = SEASONAL_CACHE / case
        names = ("local.npy", "regional.npy")
    else:
        directory = CACHE / case
        names = (f"{kind}-local.npy", f"{kind}-regional.npy")
    lat, lon = tile.latitude_slots, tile.longitude_slots
    site = np.load(directory / names[0], mmap_mode="r")[:, :, lat[:, None], lon, :]
    area = np.load(directory / names[1], mmap_mode="r")
    if case == HISTORY:
        return site, area
    active = tile.state.training_years
    return site[active], area[active]


def phase_blend(site, regional, zones):
    """Give monthly estimates more weight near well-defined wet-season transitions."""
    local = wet_rate(site)
    pooled = wet_rate(regional)[:, zones]
    climate = .65 * local + .35 * pooled
    transition = .5 * np.abs(np.roll(climate, -1, axis=0) - np.roll(climate, 1, axis=0))
    magnitude = np.quantile(climate, .90, axis=0) - np.quantile(climate, .10, axis=0)
    wetness = (.6 * local + .4 * np.roll(local, -1, axis=0)) / .18
    scale = .35 + .65 * wetness.clip(0., 1.)
    return ((.17 + .21 * (transition / .16).clip(0., 1.)
             + .07 * (magnitude / .5).clip(0., 1.)) * scale).astype(np.float32)


def fit(tile, summary, members, kind, with_replay=False):
    if tile.target in tile.training or tile.state.holdout_observed is not None:
        raise ValueError("Held-out weather cannot enter rain calibration")
    zones = region_grid()[0][tile.latitude_slots[:, None], tile.longitude_slots]
    site_parts, regional_parts = zip(*(staged(tile, case, kind) for case in tile.training), strict=True)
    local, regional = np.concatenate(site_parts), np.concatenate(regional_parts)
    training = climate_fit(tile.state, tile.training)
    kernel = .78 * training.kernel + .22 / len(local)
    site, area = project(kernel, local), project(kernel, regional)
    site_average, region_average = local.mean(axis=0), regional.mean(axis=0)
    confidence = training.support[:, None, None, None]
    baseline = None
    if with_replay:
        goal = Targets(*target_fields(site, area, site_average, region_average, zones), confidence=confidence)
        baseline = fit_adjustment(goal, summary, members)
    observed_local, observed_regions = staged(tile, HISTORY, kind)
    climate = np.load(CACHE / HISTORY / "climate.npy")
    weight, share = history_weights(climate, tile.state.projected)
    share[0] = 0.
    updated_site = historical_prior(site, observed_local, weight, share)
    updated_area = historical_prior(area, observed_regions, weight, share)
    goal = Targets(*target_fields(updated_site, updated_area, site_average, region_average, zones),
                   confidence=confidence)
    result = fit_adjustment(goal, summary, members)
    if not all(np.isfinite(values).all() for values in vars(result).values()):
        raise ValueError(f"Non-finite {kind} rain correction")
    calendar_signal = phase_blend(site_average, region_average, zones) if kind == "monthly" else None
    return result, baseline, calendar_signal


@njit(cache=True, inline="always")
def interpolate(left, right, portion):
    return left + portion * (right - left)


@njit(cache=True)
def change_phase(raw, base, occurrence, intensity, storm, reference, lower, upper, fraction, left_phase,
                 right_phase, strength):
    output = base.copy()
    for person in range(raw.shape[0]):
        for cell in range(raw.shape[1]):
            original = raw[person, cell]
            rolling = initial_rolling(original)
            previous, streak = False, 0
            for day in range(raw.shape[2]):
                mm = amount(original, day)
                rolling = advance_rolling(original, day, rolling)
                wet = mm >= 1.
                if day >= 365:
                    left, right, portion = lower[day], upper[day], fraction[day]
                    value = mm
                    if streak and LOW < mm < HIGH:
                        index = regime(previous, streak)
                        movement = interpolate(occurrence[left, cell, index], occurrence[right, cell, index], portion)
                        value *= 1. + movement * (1. - abs(mm - 1.) / (HIGH - 1.))
                    if value > 1.:
                        event = interpolate(storm[left, cell], storm[right, cell], portion)
                        mean = interpolate(intensity[left, cell], intensity[right, cell], portion)
                        normal = interpolate(reference[left, cell], reference[right, cell], portion)
                        gate = min(max((rolling / normal - .55) / .65, 0.), 1.)
                        value = 1. + (value - 1.) * (1. + mean + event * gate)
                    updated = value / MM_PER_DAY if value != mm else original[day]
                    weight = interpolate(strength[left_phase[day], cell], strength[right_phase[day], cell], portion)
                    before = base[person, cell, day]
                    output[person, cell, day] = before + weight * (updated - before)
                streak = streak + 1 if wet == previous else 1
                previous = wet
    return output


def daily_calendar(raw, seasonal, monthly, phases, blend: MonthBlend):
    count, days, height, width = raw.shape
    original = np.ascontiguousarray(raw.reshape(count, days, height * width).transpose(0, 2, 1))
    base = np.ascontiguousarray(seasonal.reshape(count, days, height * width).transpose(0, 2, 1))
    result = change_phase(original, base, monthly.occurrence, monthly.intensity, monthly.storm, monthly.storm_scale,
                          blend.lower, blend.upper, blend.fraction, blend.lower % 12, blend.upper % 12,
                          phases.reshape(12, -1))
    return np.ascontiguousarray(result.transpose(0, 2, 1)).reshape(count, days, height, width)
