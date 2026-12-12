"""Stage the coldest daily minimum in each observed month on the native grid."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import multiprocessing
import time
from pathlib import Path

import h5py
import numpy as np

from weather_quantiles import HERE, HISTORY, NATIVE_STAGE, PAST, TRAIN_SCENARIOS
from climx_analog import LAT, LON, RELEASE, official_file
from climx_native import array_metadata, as_daily_hdf5, day_bounds
from native_inputs import DAYS_IN_MONTH
from run_quantile import digest, read, record
from weather_statistics import BASE, FUTURE

CACHE = HERE / "coldest-daily-minimum"
STARTS = np.r_[0, np.cumsum(DAYS_IN_MONTH)[:-1]]


def stage(case):
    started = time.monotonic()
    history = case == HISTORY
    archive = official_file(NATIVE_STAGE.parent, "hist_train_1932_2014" if history else f"train_{case}")
    years = PAST if history else FUTURE
    shape = (len(years), 12, len(LAT), len(LON))
    folder = CACHE / case
    folder.mkdir(parents=True, exist_ok=True)
    path, stamp = folder / "minimum.npy", folder / "source.json"
    expected = {"release": RELEASE, "case": case, "variable": "tasmin", "filename": archive.name,
                "size": archive.stat().st_size, "mtime_ns": archive.stat().st_mtime_ns,
                "years": years.tolist(), "shape": list(shape), "code_sha256": digest(Path(__file__))}
    if path.is_file() and stamp.is_file():
        existing = np.load(path, mmap_mode="r")
        if read(stamp) != expected or existing.shape != shape or existing.dtype != np.float32:
            raise ValueError("The monthly minimum archive has changed")
        return case, 0.
    lat, lon, calendar = array_metadata(archive)
    np.testing.assert_allclose(lat, LAT, rtol=0., atol=1.e-5)
    np.testing.assert_allclose(lon, LON, rtol=0., atol=1.e-5)
    first, last = day_bounds(calendar, years[0], years[-1])
    reference, days = np.unique(calendar.dt.year.values[first:last], return_counts=True)
    np.testing.assert_array_equal(reference, years)
    if not (np.all(days[:-1] == 365) and days[-1] in (364, 365)):
        raise ValueError("Unexpected calendar for minimum temperature")
    temporary = path.with_suffix(".part.npy")
    out = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=shape)
    with h5py.File(archive, rdcc_nbytes=40 * 1024**2) as file:
        weather = as_daily_hdf5(file, "tasmin")
        for index, length in enumerate(days):
            start = first + 365 * index
            values = np.minimum.reduceat(weather[0, start:start + length], STARTS, axis=0)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite temperature for {case} {years[index]}")
            out[index] = values - BASE
    out.flush()
    del out
    temporary.replace(path)
    record(stamp, expected)
    return case, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive number of workers")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(stage, case) for case in (HISTORY, *TRAIN_SCENARIOS)]
        for task in as_completed(tasks):
            case, seconds = task.result()
            print(f"{case} official monthly minimum temperatures ready in {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
