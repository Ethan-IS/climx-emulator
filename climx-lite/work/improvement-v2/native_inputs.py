"""Cache official native CMIP6 daily analogs, monthly moments, and a validation grid."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import logging
import multiprocessing
from pathlib import Path
import sys
import time

import h5py
import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "improvement"))
from climx_analog import LAT, LON, RELEASE, TRAIN_SCENARIOS, VARIABLES, official_file, write_json
from climx_native import HISTORICAL_SUFFIX, SCORED_DAILY_VARIABLES, array_metadata, as_daily_hdf5

DATA_ROOT = WORK / "data/native"
STAT_ROOT = DATA_ROOT / "future-v2"
DONOR_YEARS = np.arange(2016, 2100, 3)
SAMPLE_LAT = np.arange(1, 192, 4)
SAMPLE_LON = np.arange(2, 288, 4)
THERMAL = ("tas", "tasmin", "tasmax")
WET_THRESHOLDS = (0.5, 1.0, 2.0)
DAYS_IN_MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

@dataclass(frozen=True)
class StageVariable:
    source: Path
    folder: Path
    years: np.ndarray
    months: np.ndarray
    name: str

def monthly_statistics(field: np.ndarray, name: str) -> list[np.ndarray]:
    if name in THERMAL:
        return [field.mean(axis=0), field.std(axis=0)]
    if name != "pr":
        return [field.mean(axis=0)]
    millimeters = np.maximum(field * 86400.0, 0)
    wet = millimeters >= 1
    wet_count = np.count_nonzero(wet, axis=0)
    wet_amount = np.sum(millimeters, where=wet, axis=0)
    wet_mean = np.divide(wet_amount, wet_count, out=np.ones_like(wet_amount), where=wet_count > 0)
    probabilities = [(np.count_nonzero(millimeters >= threshold, axis=0) + .5) / (len(field) + 1)
                     for threshold in WET_THRESHOLDS]
    return [millimeters.mean(axis=0), *probabilities, wet_mean]

def statistic_names(name: str) -> tuple[str, ...]:
    if name in THERMAL:
        return ("mean", "sd")
    if name == "pr":
        return ("mean_mm", "wet_05", "wet_1", "wet_2", "wet_intensity")
    return ("mean",)

def allocate(path: Path, shape: tuple[int, ...]) -> np.memmap:
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)

def stage_variable(job: StageVariable) -> dict:
    started = time.perf_counter()
    spatial = (len(LAT), len(LON))
    folder, name = job.folder, job.name
    names = statistic_names(name)
    stats = allocate(folder / f"{name}_monthly.npy", (86, 12, *spatial, len(names)))
    analogs = allocate(folder / f"{name}_analog.npy", (len(DONOR_YEARS), 365, *spatial))
    sample = None
    if name in SCORED_DAILY_VARIABLES:
        sample = allocate(folder / f"{name}_truth.npy", (len(job.years), len(SAMPLE_LAT), len(SAMPLE_LON)))
    by_year = {int(year): n for n, year in enumerate(DONOR_YEARS)}
    years = np.arange(2015, 2101)
    with h5py.File(job.source, rdcc_nbytes=64 * 1024 * 1024) as raw:
        source = as_daily_hdf5(raw, name)
        for number, year in enumerate(years):
            selected = np.flatnonzero(job.years == year)
            if not len(selected) or len(selected) != (364 if year == 2100 else 365):
                raise ValueError(f"Unexpected daily calendar for {year}")
            first, last = int(selected[0]), int(selected[-1] + 1)
            values = source[0, first:last, :, :]
            if not np.isfinite(values).all() or np.max(np.abs(values)) > 1e7:
                raise ValueError(f"Unexpected non-finite or fill values for {name} in {year}")
            if int(year) in by_year:
                analogs[by_year[int(year)]] = values
            if sample is not None:
                sample[first:last] = values[:, SAMPLE_LAT[:, None], SAMPLE_LON]
            boundaries = np.r_[0, np.cumsum(DAYS_IN_MONTH)]
            for month, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
                piece = values[start:min(stop, len(values))]
                if len(piece) != np.count_nonzero(job.months[first:last] == month + 1):
                    raise ValueError("No-leap month layout differs from the official dates")
                stats[number, month] = np.stack(monthly_statistics(piece, name), axis=-1)

    stats.flush()
    analogs.flush()
    if sample is not None:
        sample.flush()
    return {"variable": name, "statistic_channels": list(names), "seconds": time.perf_counter() - started}

def stage_scenario(scenario: str, workers: int) -> None:
    started = time.perf_counter()
    folder = STAT_ROOT / scenario
    manifest = folder / "manifest.json"
    if manifest.is_file():
        return
    folder.mkdir(parents=True, exist_ok=True)
    source = official_file(DATA_ROOT, f"train_{scenario}")
    lat, lon, calendar = array_metadata(source)
    np.testing.assert_allclose(lat, LAT, rtol=0, atol=1e-5)
    np.testing.assert_allclose(lon, LON, rtol=0, atol=1e-5)
    years, months = calendar.dt.year.values, calendar.dt.month.values
    jobs = [StageVariable(source, folder, years, months, name) for name in VARIABLES]
    items = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for record in pool.map(stage_variable, jobs):
            logging.info("%s %s staged in %.1fs", scenario, record["variable"], record["seconds"])
            items.append(record)
    write_json(manifest, {
        "scenario": scenario, "official_filename": source.name, "dataset_revision": RELEASE,
        "latitude": lat.tolist(), "longitude": lon.tolist(), "donor_years": DONOR_YEARS.tolist(),
        "validation_latitude_indices": SAMPLE_LAT.tolist(), "validation_longitude_indices": SAMPLE_LON.tolist(),
        "variables": items, "elapsed_seconds": time.perf_counter() - started,
    })
    logging.info("%s native data staging complete in %.1fs", scenario, time.perf_counter() - started)

def stage_historical_gmst() -> None:
    destination = STAT_ROOT / "native-historical-gmst.npz"
    if destination.is_file():
        return
    started = time.perf_counter()
    STAT_ROOT.mkdir(parents=True, exist_ok=True)
    source = official_file(DATA_ROOT, HISTORICAL_SUFFIX)
    lat, lon, calendar = array_metadata(source)
    dates = calendar.dt.year.values
    years = np.unique(dates)
    masses = np.cos(np.deg2rad(lat))
    masses = masses / (masses.sum() * len(lon))
    annual_region_mean = []
    with h5py.File(source, rdcc_nbytes=64 * 1024 * 1024) as raw:
        field = as_daily_hdf5(raw, "tas")
        for year in years:
            selected = np.flatnonzero(dates == year)
            weather = field[0, selected[0]:selected[-1] + 1]
            annual_region_mean.append(float(np.einsum("tij,i->", weather, masses) / len(weather)))
    temporary = destination.with_suffix(".tmp.npz")
    np.savez(temporary, years=years, temperature=annual_region_mean)
    temporary.replace(destination)
    logging.info("Historical native annual mean complete in %.1fs", time.perf_counter() - started)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=(*TRAIN_SCENARIOS, "historical"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)
    if args.source == "historical":
        stage_historical_gmst()
    else:
        stage_scenario(args.source, args.workers)

if __name__ == "__main__":
    main()
