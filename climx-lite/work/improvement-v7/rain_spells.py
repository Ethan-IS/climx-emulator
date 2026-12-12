"""Summarize wet/dry runs and five-day storm amounts from daily water flux."""
from __future__ import annotations

import numpy as np
from numba import njit


RUN_BINS = 4
REGIMES = 2 * RUN_BINS
TRIAL = 0
STAY = REGIMES
NEAR_THRESHOLD = 2 * REGIMES
DAYS, WET, WET_EXCESS, ROLL_DAYS, ROLL_SQUARE, ROLL_CUBE, ROLL_PEAK, FEATURE_COUNT = range(
    3 * REGIMES, 3 * REGIMES + 8
)
SEASONS = ("DJF", "MAM", "JJA", "SON")
LOW, HIGH = .60, 1.40
MM_PER_DAY = np.float32(86400.)


def seasons(month: np.ndarray) -> np.ndarray:
    """Map zero-based months to seasons with December grouped into DJF."""
    return ((month + 1) % 12) // 3


@njit(cache=True)
def regime(wet: bool, length: int) -> int:
    age = 0 if length == 1 else 1 if length <= 3 else 2 if length <= 7 else 3
    return age + (RUN_BINS if wet else 0)


@njit(cache=True)
def amount(values: np.ndarray, index: int) -> np.float32:
    return max(values[index] * MM_PER_DAY, np.float32(0.))


@njit(cache=True)
def initial_rolling(values: np.ndarray) -> float:
    return float(amount(values, 0)) + float(amount(values, 1))


@njit(cache=True)
def advance_rolling(values: np.ndarray, day: int, rolling: float) -> float:
    if day + 2 < len(values):
        rolling += float(amount(values, day + 2))
    if day >= 3:
        rolling -= float(amount(values, day - 3))
    return rolling


@njit(cache=True)
def _summarize(values: np.ndarray, slots: np.ndarray, nslots: int) -> np.ndarray:
    members, cells, days = values.shape
    result = np.zeros((cells, nslots, FEATURE_COUNT), dtype=np.float32)
    for cell in range(cells):
        peaks = np.empty(nslots, dtype=np.float32)
        for member in range(members):
            peaks.fill(0.)
            rain = values[member, cell]
            rolling = initial_rolling(rain)
            run, previous = 0, False
            for day in range(days):
                mm = amount(rain, day)
                rolling = advance_rolling(rain, day, rolling)
                wet = mm >= 1.
                slot = slots[day]
                if slot >= 0:
                    record = result[cell, slot]
                    record[DAYS] += 1.
                    record[WET] += wet
                    record[WET_EXCESS] += max(mm - 1., 0.)
                    if run:
                        kind = regime(previous, run)
                        record[TRIAL + kind] += 1.
                        record[STAY + kind] += wet == previous
                        record[NEAR_THRESHOLD + kind] += LOW <= mm <= HIGH
                    if day >= 2 and day + 2 < days:
                        total = max(rolling, 0.)
                        record[ROLL_DAYS] += 1.
                        record[ROLL_SQUARE] += total * total
                        record[ROLL_CUBE] += total * total * total
                        peaks[slot] = max(total, peaks[slot])
                run = run + 1 if wet == previous else 1
                previous = wet
            for slot in range(nslots):
                result[cell, slot, ROLL_PEAK] += peaks[slot]
    return result


def summarize(values: np.ndarray, slots: np.ndarray, slot_count: int) -> np.ndarray:
    members, days, lat, lon = values.shape
    by_cell = np.ascontiguousarray(values.reshape(members, days, lat * lon).transpose(0, 2, 1))
    summary = _summarize(by_cell, slots, slot_count)
    return summary.transpose(1, 0, 2).reshape(slot_count, lat, lon, FEATURE_COUNT)
