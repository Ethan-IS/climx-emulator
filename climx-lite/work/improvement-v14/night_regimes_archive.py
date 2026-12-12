"""Stage observed warm-night frequencies and cold spells from ClimX daily weather."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys
import time

import h5py
import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "improvement-v13"))
from run_quantile import digest, record
from run_v11 import TRAIN_SCENARIOS, read
from climx_analog import LAT, LON, RELEASE, official_file
from climx_native import array_metadata, as_daily_hdf5, day_bounds
from native_inputs import DAYS_IN_MONTH
from run_temperature import NATIVE_STAGE
from weather_statistics import BASE, FUTURE, HISTORY, PAST

CACHE = HERE / "night-regimes"
WARM = np.float32(293.15)
LEVELS = WARM + np.array([-1.5, -.5, 0., .5, 1.5], dtype=np.float32)
STARTS = np.r_[0, np.cumsum(DAYS_IN_MONTH)[:-1]]
WARM_COUNT = len(LEVELS)
COLD_SPELL = WARM_COUNT


@njit(cache=True)
def summarize(values, starts):
    """Use monthly temperature exceedances and the coldest smoothed daily value."""
    total, cells = values.shape
    result = np.zeros((len(starts), cells, WARM_COUNT + 1), dtype=np.float32)
    result[..., COLD_SPELL] = 500.
    for month in range(len(starts)):
        begin = starts[month]
        end = starts[month + 1] if month + 1 < len(starts) else total
        for day in range(begin, end):
            before = max(begin, day - 1)
            after = min(end - 1, day + 1)
            for cell in range(cells):
                current = values[day, cell]
                for cutoff in range(WARM_COUNT):
                    result[month, cell, cutoff] += current > LEVELS[cutoff]
                average = (float(values[before, cell]) + float(current) + float(values[after, cell])) / 3.
                if average < result[month, cell, COLD_SPELL]:
                    result[month, cell, COLD_SPELL] = average
        for cell in range(cells):
            for cutoff in range(WARM_COUNT):
                result[month, cell, cutoff] /= end - begin
            result[month, cell, COLD_SPELL] -= BASE
    return result


def stage(case):
    started = time.monotonic()
    historical = case == HISTORY
    source = official_file(NATIVE_STAGE.parent, "hist_train_1932_2014" if historical else f"train_{case}")
    years = PAST if historical else FUTURE
    shape = (len(years), 12, len(LAT), len(LON), WARM_COUNT + 1)
    folder = CACHE / case
    folder.mkdir(parents=True, exist_ok=True)
    destination, manifest = folder / "monthly.npy", folder / "source.json"
    details = {"case": case, "release": RELEASE, "variable": "tasmin", "file": source.name,
               "bytes": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns,
               "years": years.tolist(), "shape": list(shape), "warm_thresholds_kelvin": LEVELS.tolist(),
               "cold_spell_days": 3, "archive_code_sha256": digest(Path(__file__))}
    if destination.is_file() and manifest.is_file():
        if read(manifest) != details or np.load(destination, mmap_mode="r").shape != shape:
            raise ValueError(f"The observed nighttime summary differs for {case}")
        return case, 0.
    latitude, longitude, calendar = array_metadata(source)
    np.testing.assert_allclose(latitude, LAT, rtol=0., atol=1.e-5)
    np.testing.assert_allclose(longitude, LON, rtol=0., atol=1.e-5)
    first, stop = day_bounds(calendar, int(years[0]), int(years[-1]))
    unique, lengths = np.unique(calendar.dt.year.values[first:stop], return_counts=True)
    np.testing.assert_array_equal(unique, years)
    if not (np.all(lengths[:-1] == 365) and lengths[-1] in (364, 365)):
        raise ValueError(f"Unexpected no-leap calendar for {case}")
    temporary = destination.with_suffix(".part.npy")
    result = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=shape)
    with h5py.File(source, rdcc_nbytes=40 * 1024**2) as handle:
        weather = as_daily_hdf5(handle, "tasmin")
        for index, count in enumerate(lengths):
            start = first + index * 365
            raw = weather[0, start:start + count]
            if not np.isfinite(raw).all():
                raise ValueError(f"Non-finite daily minima in {case} {years[index]}")
            result[index] = summarize(raw.reshape(count, -1), STARTS).reshape(shape[1:])
    result.flush()
    del result
    temporary.replace(destination)
    record(manifest, details)
    return case, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("The worker count must be positive")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(stage, case) for case in (HISTORY, *TRAIN_SCENARIOS)]
        for completed in as_completed(pending):
            case, elapsed = completed.result()
            print(f"{case} daily extremes staged in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
