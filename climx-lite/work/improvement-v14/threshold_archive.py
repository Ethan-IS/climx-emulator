"""Summarize the two fixed climate-index temperature thresholds from daily data."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import time

import h5py
import numpy as np
from numba import njit

from night_regimes_archive import (
    HERE, LAT, LON, RELEASE, HISTORY, PAST, FUTURE, NATIVE_STAGE, STARTS, TRAIN_SCENARIOS,
    array_metadata, as_daily_hdf5, day_bounds, digest, official_file, read, record,
)

CACHE = HERE / "threshold-training"
FIELDS = ("tasmin", "tasmax")
ZERO = np.float32(273.15)
CUTOFFS = {"tasmin": (ZERO, np.float32(293.15)), "tasmax": (ZERO, np.float32(298.15))}
OFFSETS = np.array([-8., -5., -3., -2., -1.25, -.65, -.30, 0., .30, .65, 1.25, 2., 3., 5., 8.],
                   dtype=np.float32)
MIDDLE = len(OFFSETS) // 2
POINTS = len(OFFSETS)
LEVELS = {name: np.asarray(levels, dtype=np.float32)[:, None] + OFFSETS for name, levels in CUTOFFS.items()}


@njit(cache=True, inline="always")
def bin_temperature(value, levels):
    lo = 0
    hi = len(levels)
    while lo < hi:
        mid = (lo + hi) // 2
        if value > levels[mid] or (mid < POINTS and value == levels[mid]):
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def exceedance(values, starts, levels, output):
    """Compute paired exceedance counts; freezing uses the inclusive complement."""
    day_count, cells = values.shape
    slots = len(levels)
    counts = np.empty((cells, slots + 1), dtype=np.uint16)
    for month in range(len(starts)):
        begin = starts[month]
        end = starts[month + 1] if month + 1 < len(starts) else day_count
        counts.fill(0)
        for day in range(begin, end):
            for cell in range(cells):
                counts[cell, bin_temperature(values[day, cell], levels)] += 1
        for cell in range(cells):
            remaining = end - begin - counts[cell, 0]
            for index in range(slots):
                output[month, cell, index] += remaining
                remaining -= counts[cell, index + 1]


def stage(field, scenario):
    started = time.monotonic()
    historical = scenario == HISTORY
    source = official_file(NATIVE_STAGE.parent, "hist_train_1932_2014" if historical else f"train_{scenario}")
    years = PAST if historical else FUTURE
    shape = (len(years), 12, len(LAT), len(LON), 2, POINTS)
    folder = CACHE / scenario
    folder.mkdir(parents=True, exist_ok=True)
    data, meta = (folder / f"{field}.{suffix}" for suffix in ("npy", "json"))
    stat = source.stat()
    specification = {"case": scenario, "field": field, "release": RELEASE, "file": source.name,
                     "source_bytes": stat.st_size, "source_mtime_ns": stat.st_mtime_ns,
                     "years": years.tolist(), "thresholds_kelvin": LEVELS[field].tolist(), "shape": list(shape),
                     "code_sha256": digest(HERE / "threshold_archive.py")}
    if data.is_file() and meta.is_file():
        if specification != read(meta) or np.load(data, mmap_mode="r").shape != shape:
            raise ValueError(f"Incompatible threshold counts for {scenario} {field}")
        return scenario, field, 0.
    lat, lon, calendar = array_metadata(source)
    np.testing.assert_allclose(lat, LAT, rtol=0., atol=1.e-5)
    np.testing.assert_allclose(lon, LON, rtol=0., atol=1.e-5)
    start, end = day_bounds(calendar, int(years[0]), int(years[-1]))
    dates, n_days = np.unique(calendar.dt.year.values[start:end], return_counts=True)
    np.testing.assert_array_equal(dates, years)
    if not (np.all(n_days[:-1] == 365) and n_days[-1] in (364, 365)):
        raise ValueError(f"Unexpected no-leap calendar for {scenario}")
    temporary = data.with_suffix(".partial.npy")
    mapped = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=shape)
    histogram = np.zeros((12, len(LAT) * len(LON), 2 * POINTS), dtype=np.uint8)
    with h5py.File(source, rdcc_nbytes=40 * 1024**2) as file:
        weather = as_daily_hdf5(file, field)
        for year, count in enumerate(n_days):
            offset = start + year * 365
            raw = weather[0, offset:offset + count]
            if not np.isfinite(raw).all():
                raise ValueError(f"Non-finite daily temperatures for {scenario} {field} {years[year]}")
            histogram.fill(0)
            exceedance(raw.reshape(count, -1), STARTS, LEVELS[field].ravel(), histogram)
            mapped[year] = histogram.reshape(shape[1:])
    mapped.flush()
    del mapped
    temporary.replace(data)
    record(meta, specification)
    return scenario, field, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", nargs="+", choices=FIELDS, default=FIELDS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(stage, field, source) for field in args.fields for source in (HISTORY, *TRAIN_SCENARIOS)]
        for done in as_completed(jobs):
            case, field, elapsed = done.result()
            print(f"{case} {field} threshold counts staged in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
