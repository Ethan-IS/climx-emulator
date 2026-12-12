"""Stage local monthly temperature moments from official historical daily fields."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "improvement-v7"))

from run_v7 import LAT, LON, NATIVE_STAGE
from run_v6 import HISTORICAL_SUFFIX, NATIVE, RELEASE, official_file, write_json
from climx_native import array_metadata, as_daily_hdf5

FIELDS = ("tas", "tasmin", "tasmax")
FIRST_YEAR = 1965
LAST_YEAR = 2014
CACHE = NATIVE_STAGE.parent / "historical-temperature-v8"


def prepare(field: str, source: Path, groups: list[tuple[int, int]]) -> tuple[str, float]:
    start = time.monotonic()
    shape = (len(groups) // 12, 12, len(LAT), len(LON), 2)
    target = CACHE / f"{field}.npy"
    if target.is_file():
        previous = np.load(target, mmap_mode="r")
        if previous.shape != shape or previous.dtype != np.float32:
            raise ValueError(f"Historical cache does not match the official grid: {field}")
        return field, 0.
    pending = target.with_suffix(f".{os.getpid()}.part.npy")
    months = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float32, shape=shape)
    with h5py.File(source, rdcc_nbytes=24 * 1024**2) as raw:
        daily = as_daily_hdf5(raw, field)
        for i, (first, stop) in enumerate(groups):
            weather = daily[0, first:stop]
            if not np.isfinite(weather).all() or weather.min() < 130. or weather.max() > 400.:
                raise ValueError(f"Invalid historical {field} at month offset {i}")
            year, month = divmod(i, 12)
            months[year, month, ..., 0] = weather.mean(axis=0)
            months[year, month, ..., 1] = weather.std(axis=0)
    months.flush()
    del months
    pending.replace(target)
    return field, time.monotonic() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    source = official_file(NATIVE, HISTORICAL_SUFFIX)
    lat, lon, coordinate = array_metadata(source)
    np.testing.assert_allclose(lat, LAT, atol=1e-5, rtol=0.)
    np.testing.assert_allclose(lon, LON, atol=1e-5, rtol=0.)
    codes = np.asarray(coordinate.dt.year) * 12 + np.asarray(coordinate.dt.month) - 1
    months, starts, lengths = np.unique(codes, return_index=True, return_counts=True)
    expected = np.arange(FIRST_YEAR * 12, (LAST_YEAR + 1) * 12)
    selected = np.flatnonzero(np.isin(months, expected))
    np.testing.assert_array_equal(months[selected], expected)
    groups = [(int(starts[i]), int(starts[i] + lengths[i])) for i in selected]
    config = {
        "release": RELEASE, "file": source.name, "bytes": source.stat().st_size,
        "source_mtime_ns": source.stat().st_mtime_ns, "first_year": FIRST_YEAR, "last_year": LAST_YEAR,
        "fields": list(FIELDS), "channels": ["mean", "standard_deviation"],
        "source_code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    CACHE.mkdir(exist_ok=True)
    manifest = CACHE / "configuration.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != config:
        raise ValueError("The existing historical cache was prepared from different data or code")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        work = [pool.submit(prepare, name, source, groups) for name in FIELDS]
        for item in work:
            name, seconds = item.result()
            print(f"{name} historical monthly training statistics ready in {seconds:.1f}s", flush=True)
    write_json(manifest, config)


if __name__ == "__main__":
    main()
