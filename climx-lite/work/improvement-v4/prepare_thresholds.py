"""Cache observed monthly counts of daily temperature thresholds from ClimX."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import logging
import multiprocessing
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "improvement-v3"))

from prepare_v3 import DAYS_IN_MONTH, LITE, LITE_STAGE, NATIVE, NATIVE_STAGE, TRAIN_SCENARIOS, YEARS, official_file
from climx_native import array_metadata, as_daily_hdf5
from future_runner import projected_calendar

TEMPERATURE_THRESHOLDS = {"tasmin": 293.15, "tasmax": 273.15}
TEMPERATURES = tuple(TEMPERATURE_THRESHOLDS)
MONTH_LENGTHS = np.tile(DAYS_IN_MONTH, (len(YEARS), 1))
MONTH_LENGTHS[-1, -1] -= 1
MONTH_BOUNDARIES = np.r_[0, np.cumsum(DAYS_IN_MONTH)]


def cache_dir(stage: Path) -> Path:
    return stage.parent / f"{stage.name}-threshold-v4"


def exceedance(values: np.ndarray, field: str, threshold: float) -> np.ndarray:
    if field == "tasmin":
        return values > threshold
    return values >= threshold


@dataclass(frozen=True)
class Source:
    path: Path
    shape: tuple[int, int]
    folder: Path
    field: str


def prepare_count(source: Source) -> tuple[str, float]:
    started = time.perf_counter()
    path = source.folder / f"{source.field}_counts.npy"
    shape = (*MONTH_LENGTHS.shape, *source.shape)
    if path.is_file():
        existing = np.load(path, mmap_mode="r")
        if existing.shape != shape or existing.dtype != np.uint8:
            raise ValueError(f"Unexpected threshold cache layout for {path}")
        return path.parent.name + "/" + source.field, 0.
    pending = path.with_suffix(f".{os.getpid()}.part.npy")
    out = np.lib.format.open_memmap(pending, mode="w+", dtype=np.uint8, shape=shape)
    with h5py.File(source.path, rdcc_nbytes=32 * 1024**2) as raw:
        weather = as_daily_hdf5(raw, source.field)
        for year, lengths in enumerate(MONTH_LENGTHS):
            first = 365 * year
            values = weather[0, first:first + lengths.sum()]
            if not np.isfinite(values).all():
                raise ValueError(f"{source.path.name} has non-finite weather in {YEARS[year]}")
            above = exceedance(values, source.field, TEMPERATURE_THRESHOLDS[source.field])
            out[year] = np.add.reduceat(above, MONTH_BOUNDARIES[:-1], axis=0, dtype=np.uint8)
    out.flush()
    del out
    pending.replace(path)
    return path.parent.name + "/" + source.field, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resolution", choices=("lite", "native"))
    parser.add_argument("scenarios", nargs="+", choices=TRAIN_SCENARIOS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    native = args.resolution == "native"
    data, stage = (NATIVE, NATIVE_STAGE) if native else (LITE, LITE_STAGE)
    jobs = []
    for scenario in args.scenarios:
        folder = cache_dir(stage) / scenario
        folder.mkdir(parents=True, exist_ok=True)
        source = official_file(data, f"train_{scenario}")
        lat, lon, calendar = array_metadata(source)
        np.testing.assert_array_equal(calendar.values, projected_calendar().values)
        jobs.extend(Source(source, (len(lat), len(lon)), folder, field) for field in TEMPERATURES)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for name, elapsed in pool.map(prepare_count, jobs):
            logging.info("%s monthly weather counts ready in %.1fs", name, elapsed)


if __name__ == "__main__":
    main()
