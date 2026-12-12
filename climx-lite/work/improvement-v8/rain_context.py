"""Calibrate daily rainfall conditional on the co-emulated humidity and pressure."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit

from run_v7 import baseline
from calibrate_spells import Adjustment, adjust as apply_spells
from future_model import AnalogPlan
from model_v3 import daily_arrays, donor_months
from native_inputs import DAYS_IN_MONTH
from prepare_v3 import DONOR_YEARS, YEARS
from rain_spells import MM_PER_DAY, seasons


REGIMES = 18
TRIALS, WET, HEAVY, NEAR_WET, NEAR_HEAVY, FEATURES = range(6)
WET_THRESHOLD = 1.
HEAVY_THRESHOLD = 10.
WET_LOG_WIDTH = float(np.log(1.7))
HEAVY_LOG_WIDTH = float(np.log(1.65))
DAY_MONTH = np.repeat(np.arange(12), DAYS_IN_MONTH)


@njit(cache=True)
def codes(humidity, pressure, humidity_normal, pressure_normal):
    result = np.empty(humidity.shape, dtype=np.uint8)
    for source in range(result.shape[0]):
        for day in range(result.shape[1]):
            month = DAY_MONTH[day]
            for cell in range(result.shape[2]):
                q = humidity[source, day, cell] - humidity_normal[source, month, cell]
                scale = max(humidity_normal[source, month, cell], 1e-7) * .12
                wet = 0 if q < -scale else 2 if q > scale else 1
                p = pressure[source, day, cell] - pressure_normal[source, month, cell]
                low = 0 if p < -320. else 2 if p > 320. else 1
                result[source, day, cell] = wet * 3 + low
    return result


@njit(cache=True)
def context_moments(rain, bank, assignments, days, slots, totals, group_sources):
    count, n_days, cells = rain.shape
    for member in range(count):
        source_slot = member if group_sources else 0
        for day in range(n_days):
            day_of_year = days[day]
            slot = slots[day]
            codes = bank[assignments[member, day], day_of_year]
            for cell in range(cells):
                previous_wet = day_of_year != 0 and day != 0 and rain[member, day - 1, cell] * MM_PER_DAY >= 1.
                bin_index = codes[cell] + (9 if previous_wet else 0)
                stat = totals[source_slot, slot, cell, bin_index]
                mm = rain[member, day, cell] * MM_PER_DAY
                stat[TRIALS] += 1.
                stat[WET] += mm >= 1.
                stat[HEAVY] += mm >= 10.
                stat[NEAR_WET] += 1. / 1.7 <= mm <= 1.7
                stat[NEAR_HEAVY] += 10. / 1.65 <= mm <= 16.5
    return totals


def train_context(tile, sizes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bank = tuple((case, int(year)) for case in tile.training
                 for year in DONOR_YEARS if tile.state.training_years[year - YEARS[0]])
    dates = np.asarray([year for _, year in bank])
    temperatures = np.asarray([tile.state.training[case][year - YEARS[0]] for case, year in bank])
    full = AnalogPlan(bank, temperatures, np.empty((0, 0), dtype=np.int64))
    spatial = tile.root, full, tile.latitude_slots, tile.longitude_slots
    humidity = daily_arrays(spatial[0], spatial[1], "huss", *spatial[2:]).reshape(len(bank), 365, sizes)
    pressure = daily_arrays(spatial[0], spatial[1], "psl", *spatial[2:]).reshape(len(bank), 365, sizes)
    humidity_normal = donor_months(spatial[0], spatial[1], "huss", *spatial[2:])[..., 0].reshape(len(bank), 12, sizes)
    pressure_normal = donor_months(spatial[0], spatial[1], "psl", *spatial[2:])[..., 0].reshape(len(bank), 12, sizes)
    # The forecast uses a positive monthly multiplication for humidity and an additive monthly
    # pressure shift. Relative humidity anomalies and centered pressure therefore follow these donor regimes.
    regimes = codes(humidity, pressure, humidity_normal, pressure_normal)
    if not np.isfinite(humidity).all() or not np.isfinite(pressure).all():
        raise ValueError("Invalid pressure or humidity weather")
    del humidity, pressure, humidity_normal, pressure_normal
    rain = daily_arrays(spatial[0], spatial[1], "pr", *spatial[2:]).reshape(len(bank), 365, sizes)
    sources = np.broadcast_to(np.arange(len(bank))[:, None], (len(bank), 365))
    content = np.zeros((len(bank), 4, sizes, REGIMES, FEATURES), dtype=np.float32)
    context_moments(rain, regimes, sources, np.arange(365), seasons(DAY_MONTH), content, True)
    del rain
    projected = tile.state.projected
    distance = ((projected[:, None] - temperatures[None, :]) / .72) ** 2
    distance += ((YEARS[:, None] - dates[None, :]) / 32.) ** 2
    rate = np.exp(-.5 * (distance - distance.min(axis=1, keepdims=True)))
    kernel = (.75 * rate / rate.sum(axis=1, keepdims=True) + .25 / len(bank)).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        pooled = (kernel @ content.reshape(len(bank), -1)).reshape((len(YEARS) * 4, sizes, REGIMES, FEATURES))
    if not np.isfinite(pooled).all():
        raise ValueError("Non-finite training regime frequencies")
    original = tile.plans[tile.options[0].name]
    lookup = {entry: i for i, entry in enumerate(bank)}
    assignments = np.asarray([lookup[entry] for entry in original.entries])[original.assignments]
    return regimes, assignments, pooled


def shifts(expected: np.ndarray, forecast: np.ndarray, rain_feature: int,
           boundary_feature: int, width: float, margin_strength: float,
           members: int) -> np.ndarray:
    count, observed = forecast[..., TRIALS], expected[..., TRIALS]
    hits = forecast[..., rain_feature]
    target_hits = expected[..., rain_feature]
    before = hits.sum(axis=-1) / np.maximum(count.sum(axis=-1), .01)
    after = target_hits.sum(axis=-1) / np.maximum(observed.sum(axis=-1), .01)
    # Shrink rare weather regimes towards each grid cell's own seasonal wetness.
    posterior = (target_hits + 3. * after[..., None]) / (observed + 3.)
    simulated = (hits + 3. * before[..., None]) / (count + 3.)
    loss = posterior - simulated
    marginal = (count * loss).sum(axis=-1) / np.maximum(count.sum(axis=-1), .01)
    loss -= marginal[..., None] - (margin_strength * (after - before))[..., None]
    density = forecast[..., boundary_feature] / np.maximum(count, .10) / np.float32(2. * width)
    reliability = (observed / (observed + 3.)) * (count / (count + 3.))
    confidence = np.clip(members / 48., .65, 1.)
    return (.64 * confidence * reliability * loss / np.maximum(density, .045)).clip(-.28, .28).astype(np.float32)


@njit(cache=True)
def apply_context(rain, bank, assignments, days, slots, wet_shift, heavy_shift, correct_wet):
    result = rain.copy()
    for member in range(rain.shape[0]):
        for day in range(rain.shape[1]):
            day_of_year = days[day]
            slot = slots[day]
            categories = bank[assignments[member, day], day_of_year]
            for cell in range(rain.shape[2]):
                mm = rain[member, day, cell] * MM_PER_DAY
                wet_band = correct_wet and 1. / 1.7 < mm < 1.7
                storm_band = 10. / 1.65 < mm < 16.5
                if wet_band or storm_band:
                    previous = day_of_year != 0 and day != 0 and rain[member, day - 1, cell] * MM_PER_DAY >= 1.
                    kind = categories[cell] + (9 if previous else 0)
                    if wet_band:
                        sub = np.log(mm)
                        gain = wet_shift[slot, cell, kind] * (1. - abs(sub) / WET_LOG_WIDTH)
                    else:
                        sub = np.log(mm / 10.)
                        gain = heavy_shift[slot, cell, kind] * (1. - abs(sub) / HEAVY_LOG_WIDTH)
                    result[member, day, cell] = rain[member, day, cell] * np.exp(gain)
    return result


def rain_weather(job, reference: Path, layout, months):
    tile = job.core
    members = tile.options[0].members
    original = baseline(job, layout, months)
    group, days, month = layout
    slots = (group * 4 + seasons(month)).astype(np.int64)
    sizes = len(tile.latitude) * len(tile.longitude)
    with np.load(reference / f"tile-{tile.first_row:03d}-rain-parameters.npz") as saved:
        v7 = Adjustment(**{name: saved[name] for name in ("occurrence", "intensity", "storm", "storm_scale")})
    rain_bank, row_assignments, target = train_context(tile, sizes)

    def v7_weather(first):
        batch = original(first, only_rain=True)["pr"]
        return apply_spells(batch, slots, v7, 1., 1.)

    summary = np.zeros((1, *target.shape), dtype=np.float32)
    for first in range(0, members, tile.batch):
        available = v7_weather(first)
        assigned = row_assignments[group, first:first + tile.batch].T
        context_moments(available.reshape(*available.shape[:2], sizes),
                        rain_bank, assigned, days, slots, summary, False)
    summary /= members
    wet = shifts(target, summary[0], WET, NEAR_WET, WET_LOG_WIDTH, .12, members)
    heavy = shifts(target, summary[0], HEAVY, NEAR_HEAVY, HEAVY_LOG_WIDTH, .48, members)
    if not np.isfinite(wet).all() or not np.isfinite(heavy).all():
        raise ValueError("Invalid circulation calibration")

    def generate(first: int, names: tuple[str, ...]):
        available = v7_weather(first)
        assigned = row_assignments[group, first:first + tile.batch].T
        for name in names:
            rain = available if name == "v7" else apply_context(available.reshape(*available.shape[:2], sizes),
                   rain_bank, assigned, days, slots, wet, heavy, name == "circulation").reshape(available.shape)
            yield name, {"pr": rain}

    return generate
