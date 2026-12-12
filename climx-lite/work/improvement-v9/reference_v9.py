"""Build matched native work tiles and replay V8 with SSP5-8.5 held out."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import multiprocessing
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "improvement-v8"))

from run_v8 import (
    DIMENSIONS, FIXED, THERMAL_COLUMNS, Months, calendar_layout, equivalent_annual_indices,
    historical_weather, history_for, indices_xclim, projected_calendar, read, safe_workers,
    write_indices, write_json,
)
from run_v7 import (
    LITE, NATIVE_STAGE, STRATEGIES, TEST_SCENARIO, Job, WorkTile, grid, learn_gmst, plan_members,
)
from run_v3 import official_native_truth
from climx_analog import TRAIN_SCENARIOS


ADDITIONAL_HOLDOUT = "ssp585"
V8_TEMPERATURE = "historical-pattern"
V8_BASELINE = "v8"


def v7_reference(target: str) -> Path:
    suffix = "native-final" if target == TEST_SCENARIO else f"validation-{target}"
    return WORK / "improvement-v7" / suffix


def matched_jobs(target: str, output: Path, reference: Path | None = None,
                 rows: list[int] | None = None, batch: int | None = None) -> tuple[list[Job], dict]:
    native_final = target == TEST_SCENARIO
    source = reference or v7_reference("ssp126" if target == ADDITIONAL_HOLDOUT else target)
    config = read(source / "configuration.json")
    training = tuple(name for name in TRAIN_SCENARIOS if name != target)
    if target not in {*TRAIN_SCENARIOS, TEST_SCENARIO}:
        raise ValueError(f"Unknown held-out scenario {target}")
    if target != ADDITIONAL_HOLDOUT and (
        config["target"] != target or config["train"] != list(training)
        or config["ancillary_training"] != list(training) or config["forcing_only_training"]
    ):
        raise ValueError("The original V8 training split changed")
    # Only the two training scenarios and historical GMST exist in the fitting view.
    # Target greenhouse gases are read as inference features, and the withheld weather is evaluated separately.
    with TemporaryDirectory(prefix="climx-v9-training-") as name:
        fit_only = Path(name)
        for entry in (*training, "native-historical-gmst.npz"):
            (fit_only / entry).symlink_to(NATIVE_STAGE / entry)
        state = learn_gmst(training, target, native=fit_only, lite=LITE)
    if state.holdout_observed is not None or tuple(state.training) != training:
        raise ValueError("The target scenario entered calibration")
    strategy = replace(STRATEGIES["gated64"], members=config["members"])
    plan = plan_members(state, training, strategy)
    if set(name for name, _ in plan.entries) != set(training):
        raise ValueError("The analog bank contains a different training split")
    if target != ADDITIONAL_HOLDOUT:
        folder = WORK / "improvement-v6" / ("native-final" if native_final else f"extended-{target}")
        if (folder / "emulator_parameters.npz").exists():
            with np.load(folder / "emulator_parameters.npz") as old:
                for key, value in {"forecast_gmst_kelvin": state.projected, "assignments": plan.assignments,
                                   "donor_states": plan.states, **state.corrections}.items():
                    np.testing.assert_array_equal(value, old[key])
                if set(zip(old["donor_sources"], old["donor_years"], strict=True)) != set(plan.entries):
                    raise ValueError("The V8 analog bank changed")
    latitude, longitude, lat, lon = grid(NATIVE_STAGE, training[0], True, not native_final)
    np.testing.assert_array_equal(lat, config["latitude_indices"])
    np.testing.assert_array_equal(lon, config["longitude_indices"])
    tile_size = config["tile_size"]
    starts = list(range(0, len(latitude), tile_size))
    if config["tile_rows"] != starts:
        raise ValueError("Expected the complete V8 validation grid")
    if rows is not None:
        if len(set(rows)) != len(rows) or not set(rows).issubset(starts):
            raise ValueError("Unknown or overlapping tile starts")
        starts = sorted(rows)
    jobs = []
    for start in starts:
        section = slice(start, start + tile_size)
        tile = WorkTile(NATIVE_STAGE, output, lat[section], lon, latitude[section], longitude,
                        target, training, training, (strategy,), state, {strategy.name: plan}, start,
                        batch or config["batch"], True, not native_final, config["index_years"])
        jobs.append(Job(tile, source, ("v7",), config["daily_projection"], False, False))
    record = {key: config[key] for key in FIXED}
    if target == ADDITIONAL_HOLDOUT:
        from prepare_v7 import CACHE
        record.update(rain_training={case: read(CACHE / case / "configuration.json") for case in training},
                      reference_sha256=None)
    record.update(target=target, train=list(training), ancillary_training=list(training),
                  forcing_only_training=[], fitted_gmst_from=list(training),
                  donor_sources=list(dict.fromkeys(case for case, _ in plan.entries)),
                  tile_rows=starts, index_years=config["index_years"], batch=batch or config["batch"])
    return jobs, record


def replay_tile(job: Job) -> dict:
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    truth = tile.output / f"{stem}-truth.nc"
    forecast = tile.output / f"{stem}-{V8_TEMPERATURE}.nc"
    receipt = tile.output / f"{stem}-temperature-check.json"
    if receipt.is_file() and forecast.is_file() and truth.is_file():
        return read(receipt)
    started = time.monotonic()
    calendar = projected_calendar()
    history = history_for(tile)
    indices_xclim._PERCENTILE_CACHE.clear()
    if not truth.is_file():
        write_indices(official_native_truth(tile, history, calendar), truth)
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    generate = historical_weather(job, layout, months)
    coordinates = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    members = tile.options[0].members
    total = None
    for first in range(0, members, tile.batch):
        _, fields = next(generate(first, (V8_TEMPERATURE,)))
        if not all(np.isfinite(array).all() for array in fields.values()):
            raise ValueError("Non-finite V8 forecast in the additional holdout")
        daily = xr.Dataset({name: (DIMENSIONS, value) for name, value in fields.items()}, coords=coordinates)
        annual = equivalent_annual_indices(daily, history, group_years=tile.index_years, columns=THERMAL_COLUMNS)
        subtotal = annual.fillna(0).astype(np.float64).sum("realization")
        total = subtotal if total is None else total + subtotal
    write_indices((total / members).astype(np.float32), forecast)
    record = {"row": tile.first_row, "seconds": time.monotonic() - started}
    write_json(receipt, record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="V7 native validation geometry")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive number of workers")
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, config = matched_jobs(ADDITIONAL_HOLDOUT, args.out, reference=args.reference)
    manifest = args.out / "configuration.json"
    if manifest.is_file() and read(manifest) != config:
        raise ValueError("The cached V8 reference belongs to another holdout")
    write_json(manifest, config)
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(replay_tile, job) for job in jobs]
        for count, item in enumerate(as_completed(pending), 1):
            print(f"SSP5-8.5 V8 temperature and truth {count}/{len(jobs)} {item.result()}", flush=True)
    write_json(args.out / "run.json", {"configuration": config})


if __name__ == "__main__":
    main()
