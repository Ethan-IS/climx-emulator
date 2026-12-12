"""Separate the daily distribution's time response from its long-term seasonal location."""

from __future__ import annotations

import numpy as np

from native_inputs import DAYS_IN_MONTH

RETAINED = "retained-climatology-distribution"
LAGGED = "lagged-distribution-response"
INDEPENDENT = "independent-distribution-response"
COMBINED = "distribution-trend-and-cold-spells"
EVOLUTION = (RETAINED, LAGGED, INDEPENDENT, COMBINED)
MONTH_OF_DAY = np.repeat(np.arange(12), DAYS_IN_MONTH)


def center_response(values, suppress_drift=None):
    """Keep the base seasonal climatology and transfer changes in the fitted daily distribution."""
    middle = values[1:-1]
    fixed = middle.mean(axis=0, dtype=np.float64).astype(np.float32)
    departure = values - fixed
    if suppress_drift is not None:
        time_axis = np.arange(len(values), dtype=np.float32) - np.arange(1, len(values) - 1).mean()
        trend = np.einsum("y,y...->...", time_axis[1:-1], departure[1:-1], optimize=False)
        trend /= np.square(time_axis[1:-1]).sum()
        return departure - time_axis.reshape(-1, 1, 1, 1) * trend * suppress_drift
    return departure


def monthly_floor(values, dates, protect):
    if not protect:
        return np.empty((0, 0, 0), dtype=np.float32), np.empty(0, dtype=np.int64)
    months = dates // 365 * 12 + MONTH_OF_DAY[dates % 365]
    starts = np.r_[0, np.flatnonzero(np.diff(months)) + 1]
    days = np.diff(np.r_[starts, len(dates)])
    floors = np.minimum.reduceat(values, starts, axis=1)
    return floors, np.repeat(np.arange(len(starts), dtype=np.int64), days)
