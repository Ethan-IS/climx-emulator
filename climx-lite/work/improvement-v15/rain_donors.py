"""Prepare native daily precipitation trajectories from the official historical split."""
from __future__ import annotations

from pathlib import Path
import sys
import time

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path[:0] = [str(WORK / "improvement-v14"), str(WORK / "improvement-v12")]
from run_threshold_weather import digest, read, record
from climx_analog import LAT, LON, RELEASE, official_file
from climx_native import array_metadata, as_daily_hdf5, day_bounds
from rain_inputs import HISTORY, NATIVE_STAGE, PERIODS

ARCHIVE = HERE / "rain-history"
DONORS = ARCHIVE / "daily-rain.npy"
# The official historical archive ends a day early in 2014.
HISTORICAL_DONOR_YEARS = PERIODS[HISTORY][:-1]


def prepare():
    source = official_file(NATIVE_STAGE.parent, "hist_train_1932_2014")
    weather_years = HISTORICAL_DONOR_YEARS
    stats = source.stat()
    dimensions = (len(LAT), len(weather_years), 365, len(LON))
    details = {"case": HISTORY, "release": RELEASE, "file": source.name, "size": stats.st_size,
               "mtime_ns": stats.st_mtime_ns, "shape": list(dimensions), "years": weather_years.tolist(),
               "preparation_sha256": digest(Path(__file__))}
    stamp = ARCHIVE / "source.json"
    if stamp.is_file() and DONORS.is_file():
        previous = np.load(DONORS, mmap_mode="r")
        if read(stamp) != details or previous.shape != dimensions or previous.dtype != np.float32:
            raise ValueError("Historical daily rainfall does not match the organizer's training release")
        return details
    ARCHIVE.mkdir(exist_ok=True)
    lat, lon, dates = array_metadata(source)
    np.testing.assert_allclose(lat, LAT, rtol=0., atol=1.e-5)
    np.testing.assert_allclose(lon, LON, rtol=0., atol=1.e-5)
    start, stop = day_bounds(dates, int(weather_years[0]), int(weather_years[-1]))
    years, counts = np.unique(dates.dt.year.values[start:stop], return_counts=True)
    np.testing.assert_array_equal(years, weather_years)
    if not np.all(counts == 365):
        raise ValueError("A historical daily ensemble needs complete no-leap training years")
    temporary = DONORS.with_suffix(".part.npy")
    data = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=dimensions)
    with h5py.File(source, rdcc_nbytes=64 * 1024**2) as file:
        rain = as_daily_hdf5(file, "pr")
        for index, year in enumerate(weather_years):
            begin = start + index * 365
            raw = rain[0, begin:begin + 365]
            if not np.isfinite(raw).all() or raw.min() < -1.e-8:
                raise ValueError(f"Unexpected precipitation in {year}")
            data[:, index] = np.maximum(raw.transpose(1, 0, 2), 0.)
    data.flush()
    del data
    temporary.replace(DONORS)
    record(stamp, details)
    return details


if __name__ == "__main__":
    begin = time.monotonic()
    archive = prepare()
    print(f"Staged {len(archive['years'])} training trajectories in {time.monotonic() - begin:.1f}s.")
