"""Match day-to-day persistence using the daily temperature distributions."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from native_inputs import DAYS_IN_MONTH
from prepare_v3 import DONOR_YEARS
from regional_temperature import ANCHOR_DAYS

MONTH_START = np.r_[0, np.cumsum(DAYS_IN_MONTH)].astype(np.int64)


@njit(cache=True)
def moments(values, starts):
    n_years, _, cells = values.shape
    result = np.zeros((12, cells, 5), dtype=np.float64)
    for month in range(12):
        start, stop = starts[month], starts[month + 1]
        for season in range(n_years):
            for cell in range(cells):
                center = 0.
                for day in range(start, stop):
                    center += values[season, day, cell]
                center /= stop - start
                for day in range(start + 2, stop - 1):
                    this = values[season, day, cell]
                    before = values[season, day - 1, cell]
                    after = values[season, day + 1, cell]
                    earlier = values[season, day - 2, cell]
                    anomaly = this - center
                    change = this - before
                    smoothing = .5 * (before + after) - this
                    previous = .5 * (earlier + this) - before
                    result[month, cell, 0] += anomaly * anomaly
                    result[month, cell, 1] += anomaly * smoothing
                    result[month, cell, 2] += smoothing * smoothing
                    result[month, cell, 3] += change * change
                    result[month, cell, 4] += change * (smoothing - previous)
    return result


def aggregate(values):
    sites = values.shape[-2] * values.shape[-1]
    years = np.ascontiguousarray(values.reshape(-1, 365, sites))
    return moments(years, MONTH_START) / len(years)


def natural_roughness(x):
    return .5 * x[..., 3] / x[..., 0].clip(.15)


@dataclass(frozen=True)
class Filter:
    smoothing: np.ndarray
    span: np.ndarray


def fit_filter(tile, source, field, months):
    rows, columns = tile.latitude_slots, tile.longitude_slots
    current = None
    batches = range(0, tile.options[0].members, tile.batch)
    for first in batches:
        raw, _ = source(first, anchor=True)
        if raw.shape[1] != len(ANCHOR_DAYS):
            raise ValueError("Incomplete temperature anchor weather")
        results = aggregate(raw)
        current = results if current is None else current + results
    current /= len(batches)
    eligible = ((DONOR_YEARS > 2015) & (DONOR_YEARS < 2100)
                & tile.state.training_years[DONOR_YEARS - 2015])
    statistics = []
    for case in tile.training:
        visits = np.load(tile.root / case / f"{field}_analog-by-latitude.npy", mmap_mode="r")
        years = np.take(np.take(visits[rows], np.flatnonzero(eligible), axis=1), columns, axis=-1)
        statistics.append(aggregate(years.transpose(1, 2, 0, 3)))
    if tile.target in tile.training or tile.state.holdout_observed is not None:
        raise ValueError("Target weather may not enter the persistence fit")
    observed = np.stack([natural_roughness(day) for day in statistics])
    rough = natural_roughness(current)
    mass = current[..., 0].clip(.15)
    derivative = (current[..., 4] - 2. * rough * current[..., 1]) / mass
    differing = observed - rough
    sign = np.abs(differing.sum(axis=0)) / (np.abs(differing).sum(axis=0) + .005)
    support = .38 + .62 * sign
    smoothing = (support * .82 * differing.mean(axis=0) / np.minimum(derivative, -.035)).clip(-.16, .22)
    smoothing = .76 * smoothing + .12 * (np.roll(smoothing, 1, axis=0) + np.roll(smoothing, -1, axis=0))
    heterogeneity = 2. * smoothing * current[..., 1] + smoothing ** 2 * current[..., 2]
    span = np.sqrt(mass / (mass + heterogeneity).clip(.2)).clip(.84, 1.14)
    shape = (1, 12, len(rows), len(columns))
    return Filter(*(np.broadcast_to(values.reshape(shape), (86, *shape[1:])).reshape(1032, *shape[2:]).astype(np.float32)
                    for values in (smoothing, span)))


def revise(values, center, fit, months, blend, dates, lower):
    shape = values.shape
    slots = months.daily_slots[dates]
    boundaries = np.flatnonzero(np.r_[True, np.diff(slots) != 0])
    counts = np.diff(np.r_[boundaries, len(dates)]).astype(np.float32)
    expected = (np.add.reduceat(values, boundaries, axis=1) / counts[None, :, None, None]).astype(np.float32)
    # Interpolating the monthly means leaves the daily seasonal shoulder smooth.
    left = np.maximum(blend.lower[dates] - slots[0], 0)
    right = np.maximum(blend.upper[dates] - slots[0], 0)
    interpolated = expected[:, left] + blend.fraction[dates, None, None] * (expected[:, right] - expected[:, left])
    smooth = blend.apply(fit.smoothing, dates)
    amplitude = blend.apply(fit.span, dates)
    revised = values.copy()
    revised[:, 1:-1] += smooth[1:-1] * (.5 * (values[:, :-2] + values[:, 2:]) - values[:, 1:-1])
    revised = interpolated + amplitude * (revised - interpolated)
    constrain = np.minimum if lower else np.maximum
    constrain(revised, center, out=revised)
    if revised.shape != shape or not np.isfinite(revised).all():
        raise ValueError("Non-finite daily persistence forecast")
    return revised
