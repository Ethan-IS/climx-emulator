"""Cache seasonal precipitation sequences from the pinned native training data."""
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
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "improvement-v6"))

from run_v6 import LAT, LON, NATIVE, NATIVE_STAGE, RELEASE, TRAIN_SCENARIOS, official_file, projected_calendar, write_json
from climx_native import array_metadata, as_daily_hdf5
from run_v5 import rnNSE
from rain_spells import FEATURE_COUNT, SEASONS, seasons, summarize


CACHE = NATIVE_STAGE.parent / "future-v3-rain-spells-v7"


def region_grid() -> tuple[np.ndarray, np.ndarray]:
    ids, latitude = rnNSE._decode_mask()
    np.testing.assert_allclose(latitude, LAT, rtol=0., atol=1e-5)
    ocean = ids.max() + 1 + (np.arange(len(latitude)) // 32)
    groups = np.where(ids >= 0, ids, ocean[:, None])
    area = np.broadcast_to(np.cos(np.deg2rad(latitude))[:, None], groups.shape)
    return groups, area


def pool_matrix() -> csr_matrix:
    groups, area = region_grid()
    regions = groups.ravel()
    weights = area.ravel() / np.bincount(regions, weights=area.ravel())[regions]
    return csr_matrix((weights.astype(np.float32), (regions, np.arange(len(regions)))))


def clip_source(path: Path, case: str) -> dict:
    return {"release": RELEASE, "case": case, "file": path.name, "bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns, "season_order": list(SEASONS), "features": FEATURE_COUNT,
            "source_code": hashlib.sha256((HERE / "rain_spells.py").read_bytes()).hexdigest(),
            "stage_code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def prepare(case: str) -> tuple[str, float]:
    started = time.monotonic()
    source = official_file(NATIVE, f"train_{case}")
    lat, lon, dates = array_metadata(source)
    np.testing.assert_allclose(lat, LAT, atol=1e-5, rtol=0.)
    np.testing.assert_allclose(lon, LON, atol=1e-5, rtol=0.)
    np.testing.assert_array_equal(dates.values, projected_calendar().values)
    folder = CACHE / case
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "configuration.json"
    metadata = clip_source(source, case)
    latlon_shape = (86, 4, len(lat), len(lon), FEATURE_COUNT)
    matrix = pool_matrix()
    regional_shape = (86, 4, matrix.shape[0], FEATURE_COUNT)
    destinations = (folder / "local.npy", folder / "regional.npy")
    if manifest.exists():
        if json.loads(manifest.read_text()) != metadata:
            raise ValueError(f"The rain training cache is stale for {case}")
        for file, shape in zip(destinations, (latlon_shape, regional_shape), strict=True):
            values = np.load(file, mmap_mode="r")
            if values.shape != shape or values.dtype != np.float32:
                raise ValueError(f"Invalid seasonal rain cache {file}")
        return case, 0.

    pending = [path.with_suffix(f".{os.getpid()}.part.npy") for path in destinations]
    local = np.lib.format.open_memmap(pending[0], mode="w+", dtype=np.float32, shape=latlon_shape)
    regional = np.lib.format.open_memmap(pending[1], mode="w+", dtype=np.float32, shape=regional_shape)
    season = seasons(dates.dt.month.values - 1)
    with h5py.File(source, rdcc_nbytes=32 * 1024**2) as raw:
        rain = as_daily_hdf5(raw, "pr")
        for year in range(86):
            begin = year * 365
            end = min(begin + 365, len(season))
            first, last = max(begin - 8, 0), min(end + 2, len(season))
            block = rain[:, first:last]
            if not np.isfinite(block).all() or block.max() > 1.:
                raise ValueError(f"Invalid rainfall in {case} {2015 + year}")
            slots = np.full(last - first, -1, dtype=np.int64)
            slots[begin - first:end - first] = season[begin:end]
            group = summarize(block, slots, 4)
            local[year] = group
            region = matrix @ group.transpose(1, 2, 0, 3).reshape(len(lat) * len(lon), -1)
            regional[year] = region.reshape(matrix.shape[0], 4, FEATURE_COUNT).transpose(1, 0, 2)
            if (year + 1) % 20 == 0:
                print(f"{case} prepared {year + 1}/86 seasonal years", flush=True)
    local.flush()
    regional.flush()
    del local, regional
    for part, file in zip(pending, destinations, strict=True):
        part.replace(file)
    write_json(manifest, metadata)
    return case, time.monotonic() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=TRAIN_SCENARIOS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for case, elapsed in pool.map(prepare, args.cases):
            print(f"{case} training statistics ready in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
