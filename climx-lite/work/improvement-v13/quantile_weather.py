"""Generate daily weather by transporting analog sequences between fitted climate distributions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d

from weather_quantiles import CACHE, CENTRAL, FIELDS, HISTORY, MM_PER_DAY, QUANTILES, RAIN_SCALE, transform
from joint_temperature import climate_weights
from model_v3 import daily_arrays
from native_inputs import DAYS_IN_MONTH
from run_temperature import read
from temperature_check import MonthBlend

MONTHS = np.repeat(np.arange(12), DAYS_IN_MONTH)
LABEL = "climate-quantile"


def training_data(tile, field, mode):
    lat, lon = tile.latitude_slots, tile.longitude_slots
    old = []
    samples = []
    temperatures = []
    dates = []
    with np.load(tile.root / "native-historical-gmst.npz") as measured:
        history_year = measured["years"]
        history = gaussian_filter1d(measured["temperature"], 3., mode="nearest")
    for case in (*tile.training, HISTORY):
        path = CACHE / mode / case / f"{field}.npy"
        metadata = read(path.with_suffix(".json"))
        if metadata["case"] == tile.target:
            raise ValueError("Held-out weather cannot be a quantile input")
        rows = np.searchsorted(metadata["latitude_indices"], lat)
        columns = np.searchsorted(metadata["longitude_indices"], lon)
        np.testing.assert_array_equal(np.asarray(metadata["latitude_indices"])[rows], lat)
        np.testing.assert_array_equal(np.asarray(metadata["longitude_indices"])[columns], lon)
        years = [np.asarray(block) for block in metadata["years"]]
        samples.append(np.load(path, mmap_mode="r")[:, :, rows[:, None], columns, :])
        if case == HISTORY:
            trajectory = history
            offsets = [np.searchsorted(history_year, year) for year in years]
            for group, index in zip(years, offsets, strict=True):
                np.testing.assert_array_equal(history_year[index], group)
        else:
            trajectory = tile.state.training[case]
            offsets = [year - 2015 for year in years]
            if not all(tile.state.training_years[use].all() for use in offsets):
                raise ValueError("A weather block intersects an excluded time interval")
        temperatures.extend(float(trajectory[use].mean()) for use in offsets)
        dates.extend(float(block.mean()) for block in years)
        old.extend([case == HISTORY] * len(years))
    return (np.concatenate(samples), np.asarray(temperatures, dtype=np.float32),
            np.asarray(dates), np.asarray(old))


def fit_curves(tile, field):
    if tile.target in tile.training or tile.state.holdout_observed is not None:
        raise ValueError("The target scenario must be absent from calibration")
    mode = "sample" if tile.validation else "native"
    samples, climate, year, historical = training_data(tile, field, mode)
    projected = tile.state.projected.astype(np.float32)
    weights, support = climate_weights(climate, year, historical, projected, np.arange(2015, 2101))
    prior = np.where(historical, .84 * np.exp2((year - 2014) / 32.), 1.).astype(np.float32)
    prior /= prior.sum()
    origin = float(prior @ climate)
    position = np.einsum("r,rmxyq->mxyq", prior, samples, optimize=False)
    anomalies = samples - position
    signal = climate - origin
    response = np.einsum("r,rmxyq->mxyq", prior * signal, anomalies, optimize=False)
    response /= float((prior * signal) @ signal + .20**2)
    central = response[..., CENTRAL, None]
    if field == "pr":
        response = central.clip(-.82, .82) + (response - central).clip(-.70, .70)
    else:
        response = central.clip(-1.20, 8.) + (response - central).clip(-2.00, 2.00)
    response = gaussian_filter1d(response, .63, axis=0, mode="wrap")
    residual = anomalies - signal[:, None, None, None, None] * response
    correction = np.einsum("ar,rmxyq->amxyq", weights, residual, optimize=False)
    correction = gaussian_filter1d(correction, .46, axis=1, mode="wrap")
    strength = (.52 + .29 * support)[:, None, None, None, None]
    result = position + (projected - origin)[:, None, None, None, None] * response + strength * correction
    np.maximum.accumulate(result, axis=-1, out=result)
    if field == "pr":
        np.maximum(result, 0., out=result)
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite predictive quantiles for {tile.target} {field}")
    return np.ascontiguousarray(result.reshape(86 * 12, -1, len(QUANTILES)), dtype=np.float32)


def donor_curves(bank, field):
    reference = []
    for month in range(12):
        values = bank[:, MONTHS == month]
        values = transform(values, field).reshape(-1, *values.shape[2:])
        reference.append(np.quantile(values, QUANTILES, axis=0).transpose(1, 2, 0))
    return np.ascontiguousarray(np.stack(reference).reshape(12, -1, len(QUANTILES)), dtype=np.float32)


@dataclass(frozen=True)
class WeatherDistribution:
    bank: np.ndarray
    donor: np.ndarray
    climate: np.ndarray


def prepare(tile):
    plan = tile.plans[tile.options[0].name]
    if any(case not in tile.training for case, _ in plan.entries):
        raise ValueError("The donor plan does not match the permitted weather sources")
    result = {}
    for field in FIELDS:
        bank = daily_arrays(tile.root, plan, field, tile.latitude_slots, tile.longitude_slots)
        result[field] = WeatherDistribution(bank, donor_curves(bank, field), fit_curves(tile, field))
    return result


@njit(cache=True, inline="always")
def interpolate(a, b, portion):
    return a + portion * (b - a)


@njit(cache=True)
def map_daily(raw, donor, projection, before, after, donor_left, donor_right, portion, rain):
    output = np.empty_like(raw)
    points = donor.shape[-1]
    for member in range(raw.shape[0]):
        for day in range(raw.shape[1]):
            a, b, old_a, old_b = before[day], after[day], donor_left[day], donor_right[day]
            fraction = portion[day]
            for place in range(raw.shape[2]):
                value = raw[member, day, place]
                if rain:
                    value = np.log1p(max(value, 0.) * MM_PER_DAY / RAIN_SCALE)
                x, y = 0, points - 1
                while y - x > 1:
                    center = (x + y) // 2
                    pivot = interpolate(donor[old_a, place, center], donor[old_b, place, center], fraction)
                    if value <= pivot:
                        y = center
                    else:
                        x = center
                low = interpolate(donor[old_a, place, x], donor[old_b, place, x], fraction)
                high = interpolate(donor[old_a, place, y], donor[old_b, place, y], fraction)
                start = interpolate(projection[a, place, x], projection[b, place, x], fraction)
                end = interpolate(projection[a, place, y], projection[b, place, y], fraction)
                width = high - low
                if width > 1.e-6 and low <= value <= high:
                    change = start + (end - start) * (value - low) / width
                elif width <= 1.e-6 and low <= value <= high:
                    change = start
                else:
                    slope = min(1.55, max(.58, (end - start) / max(width, .025)))
                    change = start + (value - low) * slope if value < low else end + (value - high) * slope
                output[member, day, place] = (
                    np.expm1(max(0., change)) * RAIN_SCALE / MM_PER_DAY if rain else change
                )
    return output


def weather_batch(tile, fitted, layout, blend: MonthBlend, first):
    yearly, daily, _ = layout
    plan = tile.plans[tile.options[0].name]
    assigned = plan.assignments[yearly, first:first + tile.batch].T
    fields = {}
    for field, model in fitted.items():
        values = model.bank[assigned, daily[None, :]]
        raw = values.reshape(*values.shape[:2], -1)
        mapped = map_daily(raw, model.donor, model.climate, blend.lower, blend.upper, blend.lower % 12,
                           blend.upper % 12, blend.fraction, field == "pr")
        fields[field] = mapped.reshape(values.shape)
    np.minimum(fields["tasmin"], fields["tas"], out=fields["tasmin"])
    np.maximum(fields["tasmax"], fields["tas"], out=fields["tasmax"])
    return fields
