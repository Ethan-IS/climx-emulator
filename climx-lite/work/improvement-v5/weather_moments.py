"""Monthly statistics of daily weather amounts, persistence, and tails."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from numba import njit

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "improvement-v4"))

from prepare_thresholds import MONTH_LENGTHS

FIELDS = ("pr", "tasmin", "tasmax")

# Exposure and crossings at 0.5, 1 and 2 mm within each previous-day regime.
DRY_YESTERDAY, DRY_HALF, DRY_WET, DRY_TWO = range(4)
WET_YESTERDAY, WET_HALF, WET_WET, WET_TWO = range(4, 8)
WET_MASS, HEAVY_COUNT, HEAVY_EXCESS, RAIN_MASS, RAIN_SIZE = range(8, 13)
MEAN, VARIANCE, TAIL, THERMAL_SIZE = range(4)


def feature_cache(stage: Path) -> Path:
    return stage.parent / f"{stage.name}-weather-moments-v5"


@njit(cache=True)
def rain_months(values: np.ndarray, starts: np.ndarray, previous_day: np.ndarray) -> np.ndarray:
    members, days, cells = values.shape
    output = np.zeros((len(starts), cells, RAIN_SIZE), dtype=np.float32)
    for member in range(members):
        for slot in range(len(starts)):
            begin = starts[slot]
            end = starts[slot + 1] if slot + 1 < len(starts) else days
            counts = output[slot]
            for day in range(begin, end):
                for cell in range(cells):
                    value = np.float32(values[member, day, cell] * 86400.)
                    previous = previous_day[member, cell] if day == 0 else values[member, day - 1, cell]
                    wet_previous = np.float32(previous * 86400.) >= 1.
                    offset = 4 if wet_previous else 0
                    counts[cell, offset] += 1.
                    if value >= .5:
                        counts[cell, offset + 1] += 1.
                    if value >= 1.:
                        counts[cell, offset + 2] += 1.
                        counts[cell, WET_MASS] += value
                    if value >= 2.:
                        counts[cell, offset + 3] += 1.
                    if value >= 10.:
                        counts[cell, HEAVY_COUNT] += 1.
                        counts[cell, HEAVY_EXCESS] += value - 10.
                    counts[cell, RAIN_MASS] += value
    return output


@njit(cache=True)
def temperature_months(values: np.ndarray, starts: np.ndarray, cold: bool) -> np.ndarray:
    members, days, cells = values.shape
    output = np.zeros((len(starts), cells, THERMAL_SIZE), dtype=np.float32)
    for member in range(members):
        for slot in range(len(starts)):
            begin = starts[slot]
            end = starts[slot + 1] if slot + 1 < len(starts) else days
            n = end - begin
            for cell in range(cells):
                total = 0.
                square = 0.
                first = second = third = np.inf
                for day in range(begin, end):
                    value = np.float64(values[member, day, cell])
                    centered = value - 273.15
                    total += centered
                    square += centered * centered
                    extreme = value if cold else -value
                    if extreme < first:
                        third = second
                        second = first
                        first = extreme
                    elif extreme < second:
                        third = second
                        second = extreme
                    elif extreme < third:
                        third = extreme
                average = total / n
                tail = (first + second + third) / 3.
                output[slot, cell, MEAN] += average + 273.15
                output[slot, cell, VARIANCE] += max(square / n - average * average, 0.)
                output[slot, cell, TAIL] += tail if cold else -tail
    return output


def summarize_field(name: str, values: np.ndarray, starts: np.ndarray,
                    previous: np.ndarray | None = None) -> np.ndarray:
    members, days, lat, lon = values.shape
    flat = np.ascontiguousarray(values.reshape(members, days, -1))
    if name == "pr":
        prior = np.zeros((members, lat * lon), dtype=np.float32) if previous is None else previous.reshape(members, -1)
        moments = rain_months(flat, starts, prior)
    else:
        moments = temperature_months(flat, starts, name == "tasmin")
    return moments.reshape(len(starts), lat, lon, -1)


def load_moments(root: Path, training: tuple[str, ...], field: str,
                 latitude: np.ndarray, longitude: np.ndarray, available: np.ndarray) -> np.ndarray:
    result = []
    for name in training:
        data = np.load(feature_cache(root) / name / f"{field}.npy", mmap_mode="r")
        result.append(data[:, :, latitude[:, None], longitude, :][available])
    return np.concatenate(result, axis=0)
