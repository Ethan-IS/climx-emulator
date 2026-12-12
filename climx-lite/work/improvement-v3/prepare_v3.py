"""Prepare official ClimX daily analogs and monthly moments for the comparison."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import logging
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

import h5py
import numpy as np
import xarray as xr

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "improvement-v2"))
from native_inputs import DAYS_IN_MONTH, DONOR_YEARS as LEGACY_YEARS, SAMPLE_LAT, SAMPLE_LON, monthly_statistics, stage_historical_gmst
from climx_analog import LAT, LON, RELEASE, TRAIN_SCENARIOS, VARIABLES, area_mean, official_file, write_json
from climx_native import HISTORICAL_SUFFIX, SCORED_DAILY_VARIABLES, array_metadata, as_daily_hdf5

YEARS = np.arange(2015, 2101)
DONOR_YEARS = np.union1d(LEGACY_YEARS, np.arange(2015, 2100, 2))
NATIVE = WORK / "data/native"
LITE = WORK / "data/lite"
NATIVE_STAGE = NATIVE / "future-v3"
LITE_STAGE = WORK / "data/lite-v3"
SCHEMA = 1
RAIN_THRESHOLDS = np.array([0.5, 1., 2., 5., 10., 20.])


@dataclass(frozen=True)
class StageJob:
    source: Path
    folder: Path
    name: str
    shape: tuple[int, int]
    daily_years: np.ndarray
    sample: bool
    range_file_size: int | None = None


def rain_tail(piece: np.ndarray) -> list[np.ndarray]:
    rain = np.maximum(piece * 86400., 0.)
    return [(np.count_nonzero(rain >= threshold, axis=0) + .5) / (len(rain) + 1)
            for threshold in RAIN_THRESHOLDS[3:]]


def stage_variable(job: StageJob) -> tuple[str, float]:
    started = time.perf_counter()
    name = job.name
    sizes = {"monthly": (86, 12, *job.shape, 8 if name == "pr" else (2 if name.startswith("tas") else 1)),
             "analog": (len(DONOR_YEARS), 365, *job.shape)}
    if job.sample and name in SCORED_DAILY_VARIABLES:
        sizes["truth"] = (len(job.daily_years), len(SAMPLE_LAT), len(SAMPLE_LON))
    targets = {purpose: job.folder / f"{name}_{purpose}.npy" for purpose in sizes}
    if all(file.is_file() for file in targets.values()):
        return name, 0.
    pending = {purpose: file.with_suffix(f".{os.getpid()}.tmp.npy") for purpose, file in targets.items()}
    data = {purpose: np.lib.format.open_memmap(pending[purpose], mode="w+", dtype=np.float32, shape=shape)
            for purpose, shape in sizes.items()}
    boundaries = np.r_[0, np.cumsum(DAYS_IN_MONTH)]
    donor_lookup = {year: k for k, year in enumerate(DONOR_YEARS)}
    if job.range_file_size is None:
        source = job.source
    else:
        from inspect_available_native import CachedRanges
        source = CachedRanges(job.source, job.range_file_size, strict=True)
    with h5py.File(source, rdcc_nbytes=64 * 1024 * 1024) as raw:
        weather = as_daily_hdf5(raw, name)
        for k, year in enumerate(YEARS):
            time_indices = np.flatnonzero(job.daily_years == year)
            expected = 364 if year == 2100 else 365
            if len(time_indices) != expected or time_indices[-1] - time_indices[0] + 1 != expected:
                raise ValueError(f"Expected the official no-leap calendar for {name} in {year}")
            first, end = int(time_indices[0]), int(time_indices[-1]) + 1
            daily = weather[0, first:end]
            if not np.isfinite(daily).all() or np.max(np.abs(daily)) > 1e7:
                raise ValueError(f"Invalid raw weather for {name} in {year}")
            if year in donor_lookup:
                data["analog"][donor_lookup[year]] = daily
            if "truth" in data:
                data["truth"][first:end] = daily[:, SAMPLE_LAT[:, None], SAMPLE_LON]
            for month, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
                piece = daily[start:min(stop, len(daily))]
                stats = monthly_statistics(piece, name)
                if name == "pr":
                    stats.extend(rain_tail(piece))
                data["monthly"][k, month] = np.stack(stats, axis=-1)
    for purpose, matrix in data.items():
        matrix.flush()
        pending[purpose].replace(targets[purpose])
    return name, time.perf_counter() - started


def stage(source: Path, output: Path, scenario: str, workers: int, native: bool) -> None:
    started = time.perf_counter()
    filename = official_file(source, f"train_{scenario}")
    lat, lon, calendar = array_metadata(filename)
    latitude, longitude = np.asarray(LAT), np.asarray(LON)
    if not native:
        latitude, longitude = latitude.reshape(12, 16).mean(axis=1), longitude.reshape(18, 16).mean(axis=1)
    np.testing.assert_allclose(lat, latitude, atol=1e-5, rtol=0)
    np.testing.assert_allclose(lon, longitude, atol=1e-5, rtol=0)
    folder = output / scenario
    folder.mkdir(parents=True, exist_ok=True)
    stamp = folder / "manifest.json"
    config = {"dataset_revision": RELEASE, "native": native, "schema": SCHEMA,
              "official_filename": filename.name, "latitude": lat.tolist(), "longitude": lon.tolist(),
              "donor_years": DONOR_YEARS.tolist()}
    if stamp.exists():
        verified = json.loads(stamp.read_text())
        if any(verified.get(key) != value for key, value in config.items()):
            raise ValueError(f"Cache signature differs for {scenario}")
        if all((folder / f"{name}_monthly.npy").is_file() for name in VARIABLES):
            return
    jobs = [StageJob(filename, folder, name, (len(lat),len(lon)), calendar.dt.year.values, native)
            for name in VARIABLES]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for name, elapsed in pool.map(stage_variable, jobs):
            logging.info("%s %s staged in %.1fs", scenario, name, elapsed)
    config["elapsed_seconds"] = time.perf_counter() - started
    write_json(stamp, config)
    logging.info("%s cache ready in %.1fs", scenario, config["elapsed_seconds"])


def prepare_history(source: Path, output: Path, native: bool) -> None:
    output.mkdir(parents=True, exist_ok=True)
    file = output / "native-historical-gmst.npz"
    if file.exists():
        return
    pending = file.with_suffix(".tmp.npz")
    if native:
        stage_historical_gmst()
        shutil.copyfile(NATIVE / "future-v2/native-historical-gmst.npz", pending)
    else:
        with xr.open_dataset(official_file(source, HISTORICAL_SUFFIX)) as raw:
            series = area_mean(raw.tas.isel(forcing_scenario=0)).groupby("time.year").mean().load()
        np.savez(pending, years=series.year.values, temperature=series.values)
    pending.replace(file)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resolution", choices=("lite","native"))
    parser.add_argument("scenarios", nargs="+", choices=TRAIN_SCENARIOS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    native = args.resolution == "native"
    source, output = (NATIVE, NATIVE_STAGE) if native else (LITE, LITE_STAGE)
    prepare_history(source, output, native)
    for name in args.scenarios:
        stage(source, output, name, args.workers, native)


if __name__ == "__main__":
    main()
