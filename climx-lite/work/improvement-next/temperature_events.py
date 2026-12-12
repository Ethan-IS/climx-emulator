"""Calibrate frost and summer-day occurrence through the daily weather fields."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing
import os
from pathlib import Path
import sys

import h5py
import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "improvement-v5"))

from run_v5 import TRAIN_SCENARIOS, WorkTile, official_file, projected_calendar
from calibrate_daily import Months, climate_fit, climate_probability
from climx_native import array_metadata, as_daily_hdf5
from prepare_thresholds import LITE, LITE_STAGE, MONTH_BOUNDARIES, MONTH_LENGTHS, NATIVE, NATIVE_STAGE


EVENTS = {"tasmin": 273.15, "tasmax": 298.15}
NEIGHBORS = (-2., 0., 2.)


def location(stage: Path, case: str, field: str) -> Path:
    return stage.parent / f"{stage.name}-temperature-events" / case / f"{field}.npy"


def equal_or_warmer(values: np.ndarray, field: str, threshold: float) -> np.ndarray:
    return values >= threshold if field == "tasmin" else values > threshold


def count_events(values: np.ndarray, first_day: np.ndarray, field: str) -> np.ndarray:
    return np.stack([
        np.add.reduceat(equal_or_warmer(values, field, EVENTS[field] + margin), first_day, axis=1, dtype=np.uint8)
        for margin in NEIGHBORS
    ], axis=-1)


@dataclass(frozen=True)
class TrainingField:
    file: Path
    path: Path
    field: str
    shape: tuple[int, ...]


def prepare(job: TrainingField) -> str:
    if job.path.is_file():
        stored = np.load(job.path, mmap_mode="r")
        if stored.shape != job.shape or stored.dtype != np.uint8:
            raise ValueError(f"Unexpected thresholds in {job.path}")
        return str(job.path)
    job.path.parent.mkdir(parents=True, exist_ok=True)
    pending = job.path.with_suffix(f".{os.getpid()}.part.npy")
    output = np.lib.format.open_memmap(pending, mode="w+", dtype=np.uint8, shape=job.shape)
    with h5py.File(job.file, rdcc_nbytes=32 * 1024**2) as source:
        variable = as_daily_hdf5(source, job.field)
        for year, lengths in enumerate(MONTH_LENGTHS):
            start = 365 * year
            daily = variable[:, start:start + lengths.sum()]
            if not np.isfinite(daily).all():
                raise ValueError(f"{job.field} contains non-finite values for {job.file.name}")
            output[year] = count_events(daily, MONTH_BOUNDARIES[:-1], job.field)[0]
    output.flush()
    del output
    pending.replace(job.path)
    return str(job.path)


def fit_event_adjustments(tile: WorkTile, projected: dict[str, np.ndarray], members: int) -> dict[str, np.ndarray]:
    fit = climate_fit(tile.state, tile.training)
    lengths = MONTH_LENGTHS[:, :, None, None]
    eligible = tile.state.training_years
    sample = lengths * members
    support = .60 + .40 * fit.support[:, None, None, None]
    shifts = {}
    for field, counts in projected.items():
        parts = []
        for case in tile.training:
            values = np.load(location(tile.root, case, field), mmap_mode="r")
            actual = values[:, :, tile.latitude_slots[:, None], tile.longitude_slots, 1]
            parts.append(actual[eligible] / lengths[eligible])
        probability = np.concatenate(parts).astype(np.float32)
        desired = climate_probability(probability, fit, field)
        hit = counts.reshape(len(lengths), 12, len(tile.latitude), len(tile.longitude), len(NEIGHBORS)) / sample[..., None]
        density = (hit[..., 0] - hit[..., 2]) * .25
        correction = (.65 * support * (desired - hit[..., 1]) / np.maximum(density, .035)).clip(-1.30, 1.30)
        shifts[field] = correction.reshape(-1, len(tile.latitude), len(tile.longitude)).astype(np.float32)
    return shifts


def adjust_events(weather: dict[str, np.ndarray], months: Months, shifts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    corrected = dict(weather)
    for field, threshold in EVENTS.items():
        output = np.empty_like(weather[field])
        for first in range(0, output.shape[1], 730):
            dates = slice(first, first + 730)
            current = weather[field][:, dates]
            taper = np.maximum(1. - np.abs(current - threshold) / 5., 0.)
            output[:, dates] = current + taper * shifts[field][months.daily_slots[dates]]
        corrected[field] = output
    np.minimum(corrected["tasmin"], corrected["tas"], out=corrected["tasmin"])
    np.maximum(corrected["tasmax"], corrected["tas"], out=corrected["tasmax"])
    return corrected


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("resolution", choices=("native", "lite"))
    cli.add_argument("cases", choices=TRAIN_SCENARIOS, nargs="+")
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    folder, staged = (NATIVE, NATIVE_STAGE) if args.resolution == "native" else (LITE, LITE_STAGE)
    jobs = []
    for case in args.cases:
        source = official_file(folder, f"train_{case}")
        lat, lon, days = array_metadata(source)
        np.testing.assert_array_equal(days.values, projected_calendar().values)
        for field in EVENTS:
            shape = (*MONTH_LENGTHS.shape, len(lat), len(lon), len(NEIGHBORS))
            jobs.append(TrainingField(source, location(staged, case, field), field, shape))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for output in pool.map(prepare, jobs):
            print(output, flush=True)


if __name__ == "__main__":
    main()
