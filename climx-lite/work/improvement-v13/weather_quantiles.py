"""Stage empirical daily-weather distributions from the organizer's native grid."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
import hashlib
import multiprocessing
from pathlib import Path
import sys
import time

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "improvement-v11" / "bias-model"))
from weather_statistics import HISTORY, PAST
from run_temperature import NATIVE_STAGE, TRAIN_SCENARIOS, read, write_json
from climx_analog import LAT, LON, RELEASE, official_file
from climx_native import array_metadata, as_daily_hdf5, day_bounds
from native_inputs import SAMPLE_LAT, SAMPLE_LON, THERMAL

CACHE = HERE / "weather-distributions"
FIELDS = (*THERMAL, "pr")
QUANTILES = np.array([.001, .008, .025, .065, .13, .23, .36, .50, .64, .77, .87, .935, .975, .992, .999])
CENTRAL = len(QUANTILES) // 2
MM_PER_DAY = np.float32(86400.)
RAIN_SCALE = np.float32(.50)
RAIN_KG_TO_LOG = np.float32(MM_PER_DAY / RAIN_SCALE)


def year_blocks(years):
    parts = [years[i:i + 5].tolist() for i in range(0, len(years), 5)]
    if len(parts[-1]) < 3:
        final = parts.pop()
        parts[-1].extend(final)
    return parts


def transform(data, field):
    if field == "pr":
        return np.log1p(np.maximum(data, 0.) * RAIN_KG_TO_LOG)
    return data


def stage(case, field, grid):
    began = time.monotonic()
    historical = case == HISTORY
    source = official_file(NATIVE_STAGE.parent, "hist_train_1932_2014" if historical else f"train_{case}")
    latitude, longitude, calendar = array_metadata(source)
    np.testing.assert_allclose(latitude, LAT, rtol=0., atol=1.e-5)
    np.testing.assert_allclose(longitude, LON, rtol=0., atol=1.e-5)
    years = PAST if historical else np.arange(2015, 2101)
    location = year_blocks(years)
    a, b = ((SAMPLE_LAT, SAMPLE_LON) if grid == "sample" else
            (np.arange(len(latitude)), np.arange(len(longitude))))
    expected_shape = (len(location), 12, len(a), len(b), len(QUANTILES))
    file = CACHE / grid / case / f"{field}.npy"
    stamp = file.with_suffix(".json")
    file.parent.mkdir(parents=True, exist_ok=True)
    data_stat = source.stat()
    staged = NATIVE_STAGE / case / f"{field}_truth.npy" if grid == "sample" and not historical else None
    meta = {"release": RELEASE, "case": case, "field": field, "source": source.name,
            "source_size": data_stat.st_size, "source_mtime_ns": data_stat.st_mtime_ns,
            "years": location, "latitude_indices": a.tolist(), "longitude_indices": b.tolist(),
            "probabilities": QUANTILES.tolist(), "shape": list(expected_shape),
            "source_code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if staged is not None:
        meta["official_sample_cache"] = {"bytes": staged.stat().st_size, "mtime_ns": staged.stat().st_mtime_ns,
                                         "manifest_sha256": hashlib.sha256((staged.parent / "manifest.json").read_bytes()).hexdigest()}
    if file.is_file() and stamp.is_file():
        if read(stamp) != meta:
            raise ValueError(f"Stored distribution is incompatible for {case} {field}")
        return case, field, 0.
    temporary = file.with_suffix(".partial.npy")
    destination = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=expected_shape)
    time_month = calendar.dt.month.values - 1
    archive = nullcontext() if staged is not None else h5py.File(source, rdcc_nbytes=64 * 1024**2)
    with archive as raw:
        weather = np.load(staged, mmap_mode="r") if staged is not None else as_daily_hdf5(raw, field)
        for index, period in enumerate(location):
            start, stop = day_bounds(calendar, period[0], period[-1])
            if staged is not None:
                values = weather[start:stop]
            else:
                values = weather[0, start:stop]
                if grid == "sample":
                    values = values[:, a[:, None], b]
            monthly = time_month[start:stop]
            values = transform(values, field)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite weather in {source.name} {field}")
            for month in range(12):
                quantile = np.quantile(values[monthly == month], QUANTILES, axis=0)
                destination[index, month] = quantile.transpose(1, 2, 0)
    destination.flush()
    del destination
    temporary.replace(file)
    pending = stamp.with_suffix(".tmp")
    write_json(pending, meta)
    pending.replace(stamp)
    return case, field, time.monotonic() - began


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", choices=("sample", "native"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--fields", nargs="+", choices=FIELDS, default=list(FIELDS))
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.fields)) != len(args.fields):
        parser.error("Use a positive worker count and distinct fields")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(stage, name, field, args.grid) for field in args.fields
                for name in (HISTORY, *TRAIN_SCENARIOS)]
        for item in as_completed(jobs):
            case, variable, seconds = item.result()
            print(args.grid, case, variable, f"{seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
