"""Combine daily temperature forecasts using the independently fitted freezing-season spread."""

from __future__ import annotations

import numpy as np
from numba import njit

from threshold_archive import ZERO

FROST = "freezing-season-distribution"


@njit(cache=True)
def blend_freezing(original, adjusted, seasonal_spread, average, confidence):
    mixed = np.empty_like(adjusted)
    for member in range(original.shape[0]):
        for day in range(original.shape[1]):
            for cell in range(original.shape[2]):
                baseline = original[member, day, cell]
                prediction = adjusted[member, day, cell]
                distance = abs(baseline - ZERO)
                if distance >= 5.8:
                    mixed[member, day, cell] = prediction
                    continue
                spread = seasonal_spread[member, day, cell]
                if confidence == 1.0:
                    candidate = spread
                elif confidence == 0.0:
                    candidate = baseline
                else:
                    candidate = baseline + confidence * (spread - baseline)
                if distance <= 3.8:
                    mixed[member, day, cell] = candidate
                    continue
                position = min(1.0, max(0.0, (5.8 - distance) / 2.0))
                weight = position * position * (3.0 - 2.0 * position)
                mixed[member, day, cell] = min(
                    average[member, day, cell], prediction + weight * (candidate - prediction)
                )
    return mixed
