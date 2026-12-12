"""Emulate daily rainfall from a larger calendar-aligned training ensemble."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

from rain_donors import ARCHIVE, DONORS, HISTORICAL_DONOR_YEARS
from rain_inputs import CACHE, HISTORY, PERIODS
from native_inputs import DAYS_IN_MONTH
from prepare_v3 import DONOR_YEARS, YEARS
from prepare_v7 import region_grid
from rain_spells import (
    DAYS, MM_PER_DAY, NEAR_THRESHOLD, REGIMES, ROLL_PEAK, STAY, TRIAL, WET, WET_EXCESS, seasons, summarize,
)
from seasonal_rain import staged

EMPIRICAL = "fixed-daily-ensemble"
STABLE = "seasonal-climatology"
FORCED = "shrunk-seasonal-response"
MODES = (EMPIRICAL, STABLE, FORCED)
MONTH_OF_DAY = np.repeat(np.arange(12), DAYS_IN_MONTH)
BLOCK = 5


@dataclass(frozen=True)
class Reservoir:
    trajectories: np.ndarray
    entries: tuple[tuple[str, int], ...]
    adjustment: dict[str, np.ndarray]
    upper_gate: np.ndarray


def observed_weather():
    from run_threshold_weather import read
    return read(ARCHIVE / "source.json")


def weather_years(tile):
    old = np.load(CACHE / HISTORY / "climate.npy")[:len(HISTORICAL_DONOR_YEARS)]
    eligible = tile.state.training_years[DONOR_YEARS - YEARS[0]]
    eligible &= (DONOR_YEARS >= YEARS[0] + 1) & (DONOR_YEARS < YEARS[-1])
    date = DONOR_YEARS[eligible]
    entries = tuple((HISTORY, int(year)) for year in HISTORICAL_DONOR_YEARS)
    entries += tuple((name, int(year)) for name in tile.training for year in date)
    climate = np.concatenate([old, *(tile.state.training[name][date - YEARS[0]] for name in tile.training)])
    return entries, climate


def moments(values):
    days = values[..., DAYS]
    wet = values[..., WET]
    wetness = (wet + .02) / (days + .04)
    intensity = values[..., WET_EXCESS] / np.maximum(wet, .10)
    peak = values[..., ROLL_PEAK]
    half = REGIMES // 2
    run_trials = values[..., TRIAL:STAY].reshape(*days.shape, 2, half).sum(axis=-1)
    persisted = values[..., STAY:NEAR_THRESHOLD].reshape(*days.shape, 2, half).sum(axis=-1)
    run = (persisted + .02) / (run_trials + .10)
    rate = np.log(wetness / (1. - wetness))
    return np.stack([rate, np.log(.32 + intensity), np.log(1. + peak), run[..., 0], run[..., 1]], axis=-1)


def cohort(tile, members):
    if tile.target in tile.training or tile.state.holdout_observed is not None:
        raise ValueError("The target weather must be entirely held out")
    entries, climate = weather_years(tile)
    date = np.array([year for _, year in entries])
    hist = date < YEARS[0]
    projected = tile.state.projected[1:-1]
    positions = (np.arange(members) + .5) / members
    centers = np.quantile(projected, positions)
    dates = np.quantile(YEARS[1:-1], positions)
    distance = ((centers[:, None] - climate) / .51) ** 2
    time_difference = ((dates[:, None] - date) / 39.) ** 2
    # Match the whole forecast climate range while admitting recent historical weather
    # when its forcing level is comparable to the early projected years.
    cost = distance + .20 * time_difference
    _, chosen = linear_sum_assignment(cost)
    raw_prior = np.exp(-.5 * cost).mean(axis=0)
    raw_prior /= raw_prior.sum()
    region_stats = {}
    for source in (HISTORY, *tile.training):
        region = np.load(CACHE / source / "monthly-regional.npy", mmap_mode="r")
        region_stats[source] = region[:, :, :46]
    all_moments = np.stack([moments(region_stats[name][year - PERIODS[name][0]])
                            for name, year in entries]).astype(np.float64)
    month_group = seasons(np.arange(12))
    all_moments = np.stack([all_moments[:, month_group == i].mean(axis=1) for i in range(4)], axis=1)
    scale = all_moments.std(axis=0).clip(.09)
    standardized = ((all_moments - all_moments.mean(axis=0)) / scale).clip(-4., 4.)
    standardized = standardized.reshape(len(entries), -1)
    standardized /= np.sqrt(standardized.shape[1])
    climatology = np.stack([.62 * (climate - projected.mean()) / .72,
                            .28 * ((climate - projected.mean()) / .72) ** 2,
                            .27 * (date - dates.mean()) / 39., .33 * hist], axis=1)
    signals = np.concatenate([standardized, climatology], axis=1)
    if not np.isfinite(signals).all():
        raise ValueError("Non-finite rainfall donor features")
    central = np.einsum("y,yf->f", raw_prior, signals, optimize=False)
    position = signals[chosen].mean(axis=0)
    gram = np.einsum("yf,zf->yz", signals, signals, optimize=False)
    lengths = np.diag(gram)
    # Match multivariate seasonal rainfall moments of the full allowed reservoir with 48 distinct years.
    for _ in range(members):
        impact = np.einsum("yf,f->y", signals, position - central, optimize=False)
        pair_cost = lengths[chosen, None] + lengths[None, :] - 2. * gram[chosen, :]
        gain = 2. * (impact[None] - impact[chosen, None]) / members + pair_cost / members ** 2
        gain[:, chosen] = np.inf
        old, new = np.unravel_index(np.argmin(gain), gain.shape)
        if gain[old, new] >= -1.e-8:
            break
        position += (signals[new] - signals[chosen[old]]) / members
        chosen[old] = new
    return tuple(entries[index] for index in sorted(chosen))


def select_daily(tile, chosen):
    sources = {HISTORY: np.load(DONORS, mmap_mode="r")}
    for source in tile.training:
        path = tile.root / source / "pr_analog-by-latitude.npy"
        sources[source] = np.load(path, mmap_mode="r")
    rows, cols = tile.latitude_slots, tile.longitude_slots
    selected = []
    for name, year in chosen:
        years = HISTORICAL_DONOR_YEARS if name == HISTORY else DONOR_YEARS
        index = np.searchsorted(years, year)
        if years[index] != year:
            raise ValueError(f"Unarchived training date {name} {year}")
        selected.append(np.take(sources[name][rows, index], cols, axis=-1).transpose(1, 0, 2))
    result = np.stack(selected).astype(np.float32, copy=False)
    if not np.isfinite(result).all() or np.any(result < -1.e-8):
        raise ValueError("Invalid official daily trajectories")
    np.maximum(result, 0., out=result)
    return result


def blocks(values):
    used = len(values) // BLOCK * BLOCK
    return values[:used].reshape(-1, BLOCK, *values.shape[1:]).mean(axis=1)


def monthly_training(tile):
    field, regional, climates, time = [], [], [], []
    historical_climate = np.load(CACHE / HISTORY / "climate.npy")
    zones = region_grid()[0][tile.latitude_slots[:, None], tile.longitude_slots]
    names = (HISTORY, *tile.training)
    for name in names:
        historical = name == HISTORY
        local, pooled = staged(tile, name, "monthly")
        include = slice(None) if historical else tile.state.training_years
        dates = PERIODS[name][include]
        gcm = historical_climate if historical else tile.state.training[name][include]
        identify = dates < YEARS[-1]
        field.append(moments(blocks(local[identify]))[..., :3])
        regional.append(moments(blocks(pooled[identify][:, :, zones]))[..., :3])
        climates.append(blocks(gcm[identify]))
        time.append(blocks(dates[identify]))
    return [np.concatenate(items, axis=0) for items in (field, regional, climates, time)]


def weighted_trend(observed, state, weight):
    origin = float(weight @ state)
    centered = state - origin
    position = np.einsum("t,t...->...", weight, observed, optimize=False)
    variation = float(weight @ (centered ** 2))
    slope = np.einsum("t,t...->...", weight * centered, observed - position, optimize=False)
    slope /= variation + .28 ** 2
    noise = observed - position - centered.reshape(-1, 1, 1, 1, 1) * slope
    uncertainty = np.einsum("t,t...->...", weight, noise ** 2, optimize=False)
    uncertainty *= float(np.square(weight).sum()) / max(.08, variation)
    return position, slope, uncertainty, origin


def target_climate(tile, raw, members):
    local, region, state, date = monthly_training(tile)
    projected = tile.state.projected.astype(np.float64)
    center = float(projected[1:-1].mean())
    weight = np.exp(-.5 * ((state - center) / .71) ** 2)
    weight *= np.where(date < YEARS[0], .85, 1.)
    weight /= weight.sum()
    position, slope, error, origin = weighted_trend(local, state, weight)
    _, regional, _, _ = weighted_trend(region, state, weight)
    priors = np.array([.085, .095, .10], dtype=np.float64)
    reliability = priors ** 2 / (priors ** 2 + error)
    changed = (.77 * slope + .23 * regional) * reliability
    changed = gaussian_filter1d(changed.clip(-.18, .18), .54, axis=0, mode="wrap")
    stationary = position + (center - origin) * changed
    span = (projected - center).clip(state.min() - center - .22, state.max() - center + .22)
    year_signal = gaussian_filter1d(span, 2., mode="nearest")
    dynamic = stationary[None] + .66 * year_signal[:, None, None, None, None] * changed[None]
    static = np.broadcast_to(stationary, dynamic.shape)
    original = moments(raw / members)[..., :3]
    density = np.sum(raw[..., NEAR_THRESHOLD:NEAR_THRESHOLD + REGIMES], axis=-1) / raw[..., DAYS]
    target = {}
    for mode, desired in ((STABLE, static), (FORCED, dynamic)):
        wet = 1. / (1. + np.exp(-desired[..., 0]))
        old_wet = 1. / (1. + np.exp(-original[..., 0]))
        threshold = ((wet - old_wet) / np.maximum(density / .80, .023) * .74).clip(-.24, .24)
        intensity = ((desired[..., 1] - original[..., 1]) * .68).clip(-.17, .17)
        excess = ((desired[..., 2] - original[..., 2] - .85 * intensity) * .36).clip(-.10, .10)
        signals = np.stack([threshold, intensity, excess], axis=-1)
        target[mode] = np.ascontiguousarray(signals.astype(np.float32).reshape(86 * 12, -1, 3))
    upper = 1.8 * (np.exp(original[..., 1]) - .32) + 3.5
    return target, upper.reshape(12, -1).astype(np.float32)


def prepare(tile, models):
    members = tile.options[0].members
    chosen = cohort(tile, members)
    daily = select_daily(tile, chosen)
    correction, gate = target_climate(tile, summarize(daily, MONTH_OF_DAY, 12), members)
    return Reservoir(daily, chosen, {mode: correction[mode] for mode in models if mode in correction}, gate)


@njit(cache=True)
def rainfall(values, correction, upper_gate, before, after, fraction):
    changed = np.empty_like(values)
    for member in range(values.shape[0]):
        for day in range(values.shape[1]):
            left, right, portion = before[day], after[day], fraction[day]
            for point in range(values.shape[2]):
                original = values[member, day, point] * MM_PER_DAY
                crossing = max(0., 1. - abs(original - 1.) / .60)
                offsets = correction[left, point]
                later = correction[right, point]
                value = original + crossing * (offsets[0] + portion * (later[0] - offsets[0]))
                if value > 1.:
                    gate = upper_gate[left % 12, point]
                    taper = min(1., max(0., (value - gate) / max(gate, 1.)))
                    intensity = offsets[1] + portion * (later[1] - offsets[1])
                    storm = offsets[2] + portion * (later[2] - offsets[2])
                    value = 1. + (value - 1.) * np.exp(intensity + taper * storm)
                changed[member, day, point] = value / MM_PER_DAY if value != original else values[member, day, point]
    return changed


def daily_projection(bank, mode, first, count, calendar_layout, blend):
    _, days, _ = calendar_layout
    original = bank.trajectories[first:first + count, days]
    if mode == EMPIRICAL:
        return original
    shape = original.shape
    result = rainfall(original.reshape(*shape[:2], -1), bank.adjustment[mode], bank.upper_gate,
                      blend.lower, blend.upper, blend.fraction)
    return result.reshape(shape)
