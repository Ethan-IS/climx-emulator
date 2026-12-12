"""Stage official native rainfall statistics without pooling away the local rainy season."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing
from pathlib import Path
import sys
import time

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "improvement-v11" / "followup"))
from recent_rain import HISTORY_YEARS
from run_temperature import TRAIN_SCENARIOS, NATIVE_STAGE, projected_calendar, read, write_json
from climx_analog import LAT, LON, RELEASE, official_file
from climx_native import array_metadata, as_daily_hdf5, day_bounds
from native_inputs import SAMPLE_LAT, SAMPLE_LON
from prepare_v7 import pool_matrix
from rain_spells import FEATURE_COUNT, seasons, summarize

CACHE = HERE / "native-rain-statistics"
HISTORY = "history"
EARLIER = WORK / "improvement-v11" / "followup" / "daily-rain" / "historical-rain.npz"
PERIODS = {HISTORY: HISTORY_YEARS, **{name: np.arange(2015, 2101) for name in TRAIN_SCENARIOS}}


def source_manifest(case, source):
    metadata = source.stat()
    code = tuple(Path(module.__file__) for module in (
        sys.modules[__name__], sys.modules["prepare_v7"], sys.modules["rain_spells"]))
    record = {
        "case": case, "release": RELEASE, "filename": source.name, "bytes": metadata.st_size,
        "mtime_ns": metadata.st_mtime_ns, "years": PERIODS[case].tolist(),
        "sources": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in code},
        "statistics": ["monthly", "seasonal"] if case == HISTORY else ["monthly"],
    }
    if case == HISTORY:
        record["prior_holdout_replay"] = hashlib.sha256(EARLIER.read_bytes()).hexdigest()
    return record


def stage(case):
    started = time.monotonic()
    historical = case == HISTORY
    source = official_file(NATIVE_STAGE.parent, "hist_train_1932_2014" if historical else f"train_{case}")
    expected = source_manifest(case, source)
    folder = CACHE / case
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "source.json"
    names = tuple(expected["statistics"])
    if receipt.is_file():
        if read(receipt) != expected:
            raise ValueError(f"Outdated rain archive for {case}")
        for name in names:
            count = 4 if name == "seasonal" else 12
            shape = len(PERIODS[case]), count, len(LAT), len(LON), FEATURE_COUNT
            data = np.load(folder / f"{name}-local.npy", mmap_mode="r")
            if data.shape != shape or data.dtype != np.float32:
                raise ValueError(f"Unexpected {name} archive for {case}")
        return case, 0.
    lat, lon, calendar = array_metadata(source)
    np.testing.assert_allclose(lat, LAT, atol=1.e-5, rtol=0.)
    np.testing.assert_allclose(lon, LON, atol=1.e-5, rtol=0.)
    if not historical:
        np.testing.assert_array_equal(calendar.values, projected_calendar().values)
    periods = PERIODS[case]
    begin, end = day_bounds(calendar, int(periods[0]), int(periods[-1]))
    years, sizes = np.unique(calendar.dt.year.values[begin:end], return_counts=True)
    np.testing.assert_array_equal(years, periods)
    if not (np.all(sizes[:-1] == 365) and sizes[-1] in (364, 365)):
        raise ValueError("Expected complete no-leap years except the published final boundary")
    month = calendar.dt.month.values[begin:end] - 1
    keys = {"monthly": month, "seasonal": seasons(month)}
    groups = {"monthly": 12, "seasonal": 4}
    matrix = pool_matrix()
    files, stores, region = {}, {}, {}
    for name in names:
        prefix = folder / f"{name}-local.part.npy"
        files[name] = prefix
        count = groups[name]
        stores[name] = np.lib.format.open_memmap(prefix, mode="w+", dtype=np.float32,
                                                shape=(len(years), count, len(lat), len(lon), FEATURE_COUNT))
        region[name] = np.empty((len(years), count, matrix.shape[0], FEATURE_COUNT), dtype=np.float32)
    with h5py.File(source, rdcc_nbytes=32 * 1024**2) as raw:
        weather = as_daily_hdf5(raw, "pr")
        for year, days in enumerate(sizes):
            offset = year * 365
            start, stop = begin + offset, begin + offset + days
            first, last = max(0, start - 8), min(weather.shape[1], stop + 2)
            values = weather[:, first:last]
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid precipitation in {case} {years[year]}")
            for name in names:
                slots = np.pad(keys[name][offset:offset + days], (start - first, last - stop), constant_values=-1)
                statistics = summarize(values, slots, groups[name])
                stores[name][year] = statistics
                region[name][year] = np.stack([matrix @ piece for piece in
                                              statistics.reshape(groups[name], matrix.shape[1], FEATURE_COUNT)])
    for name in names:
        stores.pop(name).flush()
        files[name].replace(folder / f"{name}-local.npy")
        pending = folder / f"{name}-regional.part.npy"
        np.save(pending, region[name], allow_pickle=False)
        pending.replace(folder / f"{name}-regional.npy")
    if historical:
        with np.load(NATIVE_STAGE / "native-historical-gmst.npz") as raw:
            positions = np.searchsorted(raw["years"], years)
            np.testing.assert_array_equal(raw["years"][positions], years)
            warming = gaussian_filter1d(raw["temperature"], 3, mode="nearest")[positions]
        np.save(folder / "climate.npy", warming, allow_pickle=False)
        with np.load(EARLIER) as archived:
            seasonal = np.load(folder / "seasonal-local.npy", mmap_mode="r")
            np.testing.assert_array_equal(seasonal[:, :, SAMPLE_LAT[:, None], SAMPLE_LON], archived["local"])
            np.testing.assert_array_equal(region["seasonal"], archived["regional"])
            np.testing.assert_array_equal(warming, archived["climate"])
    write_json(receipt, expected)
    return case, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="case")
    parser.add_argument("--workers", default=3, type=int)
    args = parser.parse_args()
    if not set(args.cases).issubset(PERIODS) or len(args.cases) != len(set(args.cases)) or args.workers < 1:
        parser.error("Use distinct official training scenarios or history and a positive worker count")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(stage, case) for case in (args.cases or (HISTORY, *TRAIN_SCENARIOS))]
        for task in as_completed(tasks):
            case, seconds = task.result()
            print(f"{case} native weather statistics {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
