"""Learn submonthly and asymmetric daily temperature responses to warming."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "improvement-v10"))
from run_temperature import V8
from native_inputs import DAYS_IN_MONTH, THERMAL
from prepare_v3 import DONOR_YEARS, YEARS
from future_model import monthly_tile, seasonal_slope

PHASES = 24
CYCLE = 365
Q = np.array([.06, .20, .50, .80, .94])
PHASE_DAYS = np.rint(np.arange(PHASES) * CYCLE / PHASES).astype(int)
WINDOWS = (PHASE_DAYS[:, None] + np.arange(-14, 15)) % CYCLE
MONTHS = np.repeat(np.arange(12), DAYS_IN_MONTH)
MONTH_MIDDLE = np.cumsum(DAYS_IN_MONTH) - DAYS_IN_MONTH / 2.
MODES = ("continuous-season", "asymmetric-season")


def interpolation(source, dates):
    pixels = np.asarray(source)
    centers = np.r_[pixels[-1] - CYCLE, pixels, pixels[0] + CYCLE]
    upper = np.searchsorted(centers, dates, side="right")
    lower = upper - 1
    weight = ((dates - centers[lower]) / (centers[upper] - centers[lower])).astype(np.float32)
    return (lower - 1) % len(pixels), (upper - 1) % len(pixels), weight


PHASE_LOW, PHASE_HIGH, PHASE_MIX = interpolation(PHASE_DAYS, np.arange(CYCLE))
MONTH_LOW, MONTH_HIGH, MONTH_MIX = interpolation(MONTH_MIDDLE, np.arange(CYCLE))


def calendar_expand(values, low, high, fraction):
    shape = len(fraction), *(1,) * (values.ndim - 1)
    return values[low] + fraction.reshape(shape) * (values[high] - values[low])


def daily_observations(tile, field, active):
    data = []
    rows, cols = tile.latitude_slots, tile.longitude_slots
    for scenario in tile.training:
        mapped = np.load(tile.root / scenario / f"{field}_analog-by-latitude.npy", mmap_mode="r")
        values = np.take(mapped[rows][:, active], cols, axis=-1).transpose(1, 2, 0, 3)
        data.append(np.ascontiguousarray(values).reshape(active.sum(), CYCLE, -1))
    return np.concatenate(data)


def window_bands(observed, include_tails):
    centers, quantiles = [], []
    for days in WINDOWS:
        daily = observed[:, days]
        centers.append(np.mean(daily, axis=1, dtype=np.float32))
        if include_tails:
            quantiles.append(np.quantile(daily, Q, axis=1).transpose(1, 2, 0).astype(np.float32))
    return np.stack(centers, axis=1), np.stack(quantiles, axis=1) if include_tails else None


def response(samples, global_anomaly):
    numerator = np.einsum("t,t...->...", global_anomaly, samples, optimize=False)
    denominator = float(np.sum(global_anomaly ** 2) + .25 ** 2 * len(global_anomaly))
    return gaussian_filter1d(numerator / denominator, .82, axis=0, mode="wrap")


@dataclass(frozen=True)
class Response:
    daily_shift: np.ndarray
    daily_q: np.ndarray | None
    daily_q_slope: np.ndarray | None
    daily_q_extra: np.ndarray | None
    control: float
    median_correction: float
    tail_correction: float


def fit(tile, field, tails):
    active = tile.state.training_years[DONOR_YEARS - YEARS[0]]
    climatology = np.concatenate([tile.state.training[case][DONOR_YEARS[active] - YEARS[0]]
                                 for case in tile.training]).astype(np.float32)
    control = float(climatology.mean())
    anomaly = climatology - control
    raw = daily_observations(tile, field, active)
    fine, ranks = window_bands(raw, tails)
    day_response = calendar_expand(response(fine, anomaly), PHASE_LOW, PHASE_HIGH, PHASE_MIX)
    coarse_response = np.stack([day_response[MONTHS == month].mean(axis=0) for month in range(12)])
    interpolated = calendar_expand(coarse_response, MONTH_LOW, MONTH_HIGH, MONTH_MIX)
    phase = day_response - interpolated
    # The existing response is piecewise constant by month. Retain its fitted mean,
    # replacing the monthly step and adding the smooth within-month weather response.
    raw_monthly = monthly_tile(tile.root, tile.training, field, tile.latitude_slots,
                               tile.longitude_slots, tile.state.training_years)
    learned = np.concatenate([tile.state.training[case][tile.state.training_years]
                              for case in tile.training]).astype(np.float32)
    learned -= learned.mean()
    baseline = seasonal_slope(raw_monthly[..., 0], learned).reshape(12, -1).clip(-1.5, 6.)
    daily = calendar_expand(baseline, MONTH_LOW, MONTH_HIGH, MONTH_MIX)
    shift = (.70 * (daily - baseline[MONTHS]) + .60 * phase).clip(-.48, .48).astype(np.float32)
    if not tails:
        return Response(shift, None, None, None, control, float(np.abs(shift).mean()), 0.)
    q_slope = response(ranks, anomaly)
    q_ref = gaussian_filter1d(ranks.mean(axis=0), .72, axis=0, mode="wrap")
    relative = q_ref - q_ref[..., 2, None]
    thermal_spread = seasonal_slope(np.log(np.maximum(raw_monthly[..., 1], .2)), learned).reshape(12, -1)
    sampled_spread = calendar_expand(thermal_spread.clip(-.30, .30), MONTH_LOW, MONTH_HIGH, MONTH_MIX)[PHASE_DAYS]
    inherited = .65 * sampled_spread[..., None] * relative
    potential = q_slope - q_slope[..., 2, None] - inherited
    # Distribution-shape changes are smaller and noisier than location changes.
    residual = (.55 * potential).clip(-.32, .32)
    for index, predecessor in ((1, 2), (0, 1), (3, 2), (4, 3)):
        width = np.abs(q_ref[..., index] - q_ref[..., predecessor])
        limit = .135 * np.maximum(width, .08)
        residual[..., index] = residual[..., predecessor] + (
            residual[..., index] - residual[..., predecessor]).clip(-limit, limit)
    daily_q = calendar_expand(q_ref, PHASE_LOW, PHASE_HIGH, PHASE_MIX)
    daily_q_slope = calendar_expand(q_slope, PHASE_LOW, PHASE_HIGH, PHASE_MIX)
    daily_q_extra = calendar_expand(residual, PHASE_LOW, PHASE_HIGH, PHASE_MIX)
    return Response(shift, daily_q, daily_q_slope, daily_q_extra, control,
                    float(np.abs(shift).mean()), float(np.abs(residual).mean()))


@njit(cache=True, inline="always")
def point(x, y, values, slope, residual, level, power):
    last = values[0] + slope[0] * level
    if x <= last:
        return y + residual[0] * power
    for i in range(1, len(values)):
        edge = max(values[i] + slope[i] * level, last + .10)
        if x <= edge:
            mix = (x - last) / (edge - last)
            return y + (residual[i - 1] + mix * (residual[i] - residual[i - 1])) * power
        last = edge
    return y + residual[-1] * power


@njit(cache=True)
def apply_asymmetry(weather, base, delta, projected, positions, slopes, additional, year, day):
    out = np.empty_like(base)
    for member in range(weather.shape[0]):
        for t in range(weather.shape[1]):
            weight = delta[member, year[t]]
            center = projected[year[t]]
            for cell in range(weather.shape[2]):
                value = base[member, t, cell]
                if weight == 0.:
                    out[member, t, cell] = value
                    continue
                at = day[t]
                out[member, t, cell] = point(
                    weather[member, t, cell], value, positions[at, cell],
                    slopes[at, cell], additional[at, cell], center, weight,
                )
    return out


def alter(fields, fitted, tile, layout, first, asymmetry):
    years, days, _ = layout
    count = len(fields["tas"])
    strategy = tile.options[0]
    analogs = tile.plans[strategy.name]
    states = analogs.states[analogs.assignments[:, first:first + count]].T
    delta = (tile.state.projected[None, :] - states).clip(-2.40, 2.40).astype(np.float32)
    # V10 handles the first trajectory year with its independent initial-state model.
    delta[:, 0] = 0.
    result = {}
    for field, weather in fields.items():
        estimate = fitted[field]
        adjusted = np.empty_like(weather)
        for start in range(0, len(years), 1460):
            part = slice(start, start + 1460)
            cohort_volume = delta[:, years[part], None]
            values = np.ascontiguousarray(weather[:, part]).reshape(count, len(days[part]), -1)
            updated = values + cohort_volume * estimate.daily_shift[days[part]]
            if asymmetry and estimate.daily_q is not None:
                levels = (tile.state.projected - estimate.control).clip(-2.60, 2.60).astype(np.float32)
                updated = apply_asymmetry(values, updated, delta, levels, estimate.daily_q,
                                           estimate.daily_q_slope, estimate.daily_q_extra,
                                           years[part], days[part])
            adjusted[:, part] = updated.reshape(weather[:, part].shape)
        result[field] = adjusted
    np.minimum(result["tasmin"], result["tas"], out=result["tasmin"])
    np.maximum(result["tasmax"], result["tas"], out=result["tasmax"])
    return result
