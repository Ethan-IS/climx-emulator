"""Prepare monthly daily-temperature summaries from the permitted ClimX weather."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import sys
import time

import h5py
import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
WORK = RESEARCH.parent
sys.path.insert(0, str(WORK / "improvement-v10"))
from run_temperature import NATIVE_STAGE, TRAIN_SCENARIOS, read, write_json
from climx_analog import RELEASE, official_file
from climx_native import array_metadata, as_daily_hdf5, day_bounds
from native_inputs import DAYS_IN_MONTH
from prepare_v7 import pool_matrix

HISTORY = "history"
CACHE = HERE / "native-temperature-statistics"
PAST = np.arange(1965, 2015)
FUTURE = np.arange(2015, 2101)
MEAN, FREEZING, WARM, COLD = range(4)
COUNT = 4
BASE = 273.15
THRESHOLDS = (273.15, 293.15)
WIDTHS = (1.05, 1.05)


@njit(cache=True, inline="always")
def above(value, center, width):
    distance = (value - center) / width
    if distance <= -1.:
        return 0., 0.
    if distance >= 1.:
        return 1., 0.
    return .50 + .75 * distance - .25 * distance ** 3, .75 * (1. - distance ** 2) / width


@njit(cache=True, inline="always")
def amplitude(value, thermal_pivot):
    frost = max(0., 1. - abs(value - THRESHOLDS[0]) / 4.5)
    warm = max(0., 1. - abs(value - THRESHOLDS[1]) / 4.5)
    cold = min(1., max(0., (thermal_pivot + 7. - value) / 8.))
    return frost, warm, cold


@njit(cache=True)
def summarize(series, starts, pivots, gradients):
    """Summarize real daily weather and, optionally, the Jacobian of a daily transform."""
    members, cells, n_days = series.shape
    blocks = len(starts)
    averages = np.zeros((blocks, cells, COUNT), dtype=np.float32)
    derivatives = np.zeros((blocks, cells, COUNT, 3), dtype=np.float32)
    for cell in range(cells):
        for month in range(blocks):
            first = starts[month]
            end = starts[month + 1] if month + 1 < blocks else n_days
            length = end - first
            pivot = pivots[month, cell] + BASE
            for realization in range(members):
                cold1 = cold2 = cold3 = 500.
                for day in range(first, end):
                    temp = series[realization, cell, day]
                    averages[month, cell, MEAN] += (temp - BASE) / length
                    freeze, df = above(temp, THRESHOLDS[0], WIDTHS[0])
                    tropical, dt = above(temp, THRESHOLDS[1], WIDTHS[1])
                    averages[month, cell, FREEZING] += freeze / length
                    averages[month, cell, WARM] += tropical / length
                    if temp < cold1:
                        cold3, cold2, cold1 = cold2, cold1, temp
                    elif temp < cold2:
                        cold3, cold2 = cold2, temp
                    elif temp < cold3:
                        cold3 = temp
                    if gradients:
                        signal = amplitude(temp, pivot)
                        for i in range(3):
                            derivatives[month, cell, MEAN, i] += signal[i] / length
                            derivatives[month, cell, FREEZING, i] += df * signal[i] / length
                            derivatives[month, cell, WARM, i] += dt * signal[i] / length
                averages[month, cell, COLD] += (cold1 + cold2 + cold3) / 3. - BASE
                if gradients:
                    for temp in (cold1, cold2, cold3):
                        signal = amplitude(temp, pivot)
                        for i in range(3):
                            derivatives[month, cell, COLD, i] += signal[i] / 3.
    return averages, derivatives


def provenance(source):
    return {
        "file": source.name, "size": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns,
        "release": RELEASE, "source_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def stage(name):
    started = time.monotonic()
    archive = name == HISTORY
    source = official_file(NATIVE_STAGE.parent, "hist_train_1932_2014" if archive else f"train_{name}")
    years = PAST if archive else FUTURE
    lat, lon, dates = array_metadata(source)
    begin, stop = day_bounds(dates, int(years[0]), int(years[-1]))
    actual = dates.dt.year.values[begin:stop]
    known, sizes = np.unique(actual, return_counts=True)
    np.testing.assert_array_equal(known, years)
    if not (np.all(sizes[:-1] == 365) and sizes[-1] in (364, 365)):
        raise ValueError(f"Unexpected dates in {source.name}")
    shape = (len(years), 12, len(lat), len(lon), COUNT)
    rough = pool_matrix()
    meta = {**provenance(source), "years": years.tolist(), "shape": list(shape)}
    directory = CACHE / name
    directory.mkdir(parents=True, exist_ok=True)
    one, two, stamp = (directory / leaf for leaf in ("local.npy", "regional.npy", "source.json"))
    if stamp.is_file() and one.is_file() and two.is_file():
        if read(stamp) != meta:
            raise ValueError(f"Stored summary does not match {source}")
        return name, 0.
    pending = one.with_suffix(".part.npy")
    local = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float32, shape=shape)
    region = np.empty((len(years), 12, rough.shape[0], COUNT), dtype=np.float32)
    empty = np.zeros((12, len(lat) * len(lon)), dtype=np.float32)
    monthly = np.r_[0, DAYS_IN_MONTH.cumsum()[:-1]]
    with h5py.File(source, rdcc_nbytes=24 * 1024**2) as raw:
        weather = as_daily_hdf5(raw, "tasmin")
        for i, size in enumerate(sizes):
            block = weather[0, begin + 365 * i:begin + 365 * i + size]
            if not np.isfinite(block).all():
                raise ValueError(f"Non-finite minimum temperature in {source.name}")
            row = np.ascontiguousarray(block.reshape(size, -1).T[None, ...])
            summary = summarize(row, monthly, empty, False)[0]
            local[i] = summary.reshape(12, len(lat), len(lon), COUNT)
            region[i] = np.stack([rough @ month for month in summary])
    local.flush()
    del local
    pending.replace(one)
    regional_pending = two.with_suffix(".part.npy")
    np.save(regional_pending, region, allow_pickle=False)
    regional_pending.replace(two)
    write_json(stamp, meta)
    return name, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(stage, case) for case in (HISTORY, *TRAIN_SCENARIOS)]
        for item in as_completed(jobs):
            print(*item.result(), flush=True)


if __name__ == "__main__":
    main()
