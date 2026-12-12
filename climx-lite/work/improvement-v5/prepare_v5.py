"""Cache V5 weather statistics using only organizer-provided training scenarios."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import logging
import multiprocessing
import os
from pathlib import Path
import time

import h5py
import numpy as np

from weather_moments import FIELDS, RAIN_SIZE, THERMAL_SIZE, feature_cache, summarize_field
from prepare_thresholds import LITE, LITE_STAGE, MONTH_BOUNDARIES, MONTH_LENGTHS, NATIVE, NATIVE_STAGE
from climx_analog import TRAIN_SCENARIOS, official_file
from climx_native import array_metadata, as_daily_hdf5
from future_runner import projected_calendar


@dataclass(frozen=True)
class Job:
    source: Path
    target: Path
    field: str
    shape: tuple[int, int]


def run(job: Job) -> tuple[str, float]:
    started = time.perf_counter()
    features = RAIN_SIZE if job.field == "pr" else THERMAL_SIZE
    shape = (*MONTH_LENGTHS.shape, *job.shape, features)
    if job.target.is_file():
        existing = np.load(job.target, mmap_mode="r")
        if existing.shape != shape or existing.dtype != np.float32:
            raise ValueError(f"Unexpected weather statistics in {job.target}")
        return str(job.target), 0.
    pending = job.target.with_suffix(f".{os.getpid()}.part.npy")
    store = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float32, shape=shape)
    with h5py.File(job.source, rdcc_nbytes=32 * 1024**2) as raw:
        weather = as_daily_hdf5(raw, job.field)
        for year, lengths in enumerate(MONTH_LENGTHS):
            first = year * 365
            daily = weather[:, first:first + lengths.sum()]
            if not np.isfinite(daily).all():
                raise ValueError(f"Invalid official training field at year offset {year}")
            prior = weather[:, first - 1] if first and job.field == "pr" else None
            store[year] = summarize_field(job.field, daily, MONTH_BOUNDARIES[:-1], prior)
    store.flush()
    del store
    pending.replace(job.target)
    return str(job.target), time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resolution", choices=("native", "lite"))
    parser.add_argument("scenarios", nargs="+", choices=TRAIN_SCENARIOS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data, stage = (NATIVE, NATIVE_STAGE) if args.resolution == "native" else (LITE, LITE_STAGE)
    jobs = []
    for case in args.scenarios:
        source = official_file(data, f"train_{case}")
        lat, lon, axis = array_metadata(source)
        np.testing.assert_array_equal(axis.values, projected_calendar().values)
        output = feature_cache(stage) / case
        output.mkdir(parents=True, exist_ok=True)
        jobs.extend(Job(source, output / f"{field}.npy", field, (len(lat), len(lon))) for field in FIELDS)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for name, elapsed in pool.map(run, jobs):
            logging.info("Prepared %s in %.1fs", name, elapsed)


if __name__ == "__main__":
    main()
