"""Evaluate the original weather transformations once per calendar month."""
from __future__ import annotations

import numpy as np

from calibrate_daily import Months
from climx_analog import MULTIPLICATIVE_FLOORS
from model_v3 import DailyTileModel, rain_cutoff
from native_inputs import THERMAL


def monthly_rain(model: DailyTileModel, selected: np.ndarray, day: np.ndarray,
                 month: np.ndarray, year: np.ndarray, donor: np.ndarray, target: np.ndarray,
                 calendar: Months) -> np.ndarray:
    anchor_low, anchor_high = model.corrections.rain
    start = calendar.starts
    months, years = month[start], year[start]
    donor_climate, target_climate = donor[:, start], target[start]
    mean = model.moments[3]
    climate_delta = (target_climate[None, :] - donor_climate).astype(np.float32)[:, :, None, None]
    rain = model.moments[1]
    scale = rain.intensity_trend[months][None, ...]
    wet = .65 * (rain.wet_trend / rain.wet_density)[months][None, ...] * climate_delta
    intensity = .70 * scale * climate_delta
    np.exp(np.clip(wet, -.9, .9, out=wet), out=wet)
    np.exp(np.clip(intensity, -.9, .9, out=intensity), out=intensity)
    p1 = rain_cutoff(anchor_low, 1., years, months, mean, target_climate, donor_climate)
    p10 = rain_cutoff(anchor_high, 10., years, months, mean, target_climate, donor_climate)
    wet_slope = 9. / (p10 - p1)
    tail = np.exp((.33 * scale * climate_delta).clip(-.35, .35))
    weight = model.corrections.rain_weight[years, None, None]
    weather = model.weather["pr"]
    output = np.empty((len(selected), len(day), *weather.shape[-2:]), dtype=np.float32)
    for index in range(0, len(day), 730):
        use = slice(index, index + 730)
        slots = calendar.daily_slots[use]
        original = weather[selected[:, use], day[None, use]] * 86400.
        mm = np.maximum(original, 0.)
        threshold = wet[:, slots]
        value = np.where(mm <= threshold, mm / threshold, 1. + (mm - threshold) * intensity[:, slots])
        base = (value / 86400.).astype(np.float32)
        lower = p1[:, slots]
        upper = p10[:, slots]
        slope = wet_slope[:, slots]
        adjusted = np.where(original <= lower, original / lower,
                            1. + (np.minimum(original, upper) - lower) * slope
                            + np.maximum(original - upper, 0.) * slope * tail[:, slots])
        anchored = (np.maximum(adjusted, 0.) / 86400.).astype(np.float32)
        base += weight[slots] * (anchored - base)
        output[:, use] = base
    return output


def project_monthly(name: str, model: DailyTileModel, selected: np.ndarray, day: np.ndarray,
                    month: np.ndarray, year: np.ndarray, donor: np.ndarray, target: np.ndarray,
                    calendar: Months) -> np.ndarray:
    if name == "pr":
        return monthly_rain(model, selected, day, month, year, donor, target, calendar)
    if name not in THERMAL and model.ancillary_states is not None:
        donor = model.ancillary_states[selected]
    first = calendar.starts
    months, years = month[first], year[first]
    donor_climate, target_climate = donor[:, first], target[first]
    delta = (target_climate[None, :] - donor_climate).astype(np.float32)[:, :, None, None]
    bank = model.weather[name]
    output = np.empty((len(selected), len(day), *bank.shape[-2:]), dtype=np.float32)
    if name in THERMAL:
        stats = model.moments[0][name]
        slope = stats.trend[months][None, ...]
        reference = stats.position[months][None, ...] + slope * (donor_climate[:, :, None, None] - model.moments[3])
        reference = reference.astype(np.float32)
        spread = .65 * stats.spread_trend[months][None, ...] * delta
        np.exp(np.clip(spread, -.35, .35, out=spread), out=spread)
        shift = slope * delta
        offset = model.corrections.thermal[name][years, months]
        for index in range(0, len(day), 730):
            use = slice(index, index + 730)
            slots = calendar.daily_slots[use]
            analog = bank[selected[:, use], day[None, use]]
            analog += (analog - reference[:, slots]) * (spread[:, slots] - 1)
            output[:, use] = analog + shift[:, slots]
            output[:, use] += offset[slots]
    else:
        shift = model.moments[2][name][months][None, ...] * delta
        multiply = name in MULTIPLICATIVE_FLOORS
        if multiply:
            np.exp(np.clip(shift, -.8, .8, out=shift), out=shift)
        for index in range(0, len(day), 730):
            use = slice(index, index + 730)
            slots = calendar.daily_slots[use]
            analog = bank[selected[:, use], day[None, use]]
            if multiply:
                analog *= shift[:, slots]
                np.maximum(analog, 0., out=analog)
                output[:, use] = analog
            else:
                output[:, use] = analog + shift[:, slots]
    return output
