"""Hold out a scenario and score native daily predictions on its published 16×16 block means."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import logging
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from native_inputs import STAT_ROOT, WORK
from climx_analog import (
    CLIMX_INDEX_COLUMNS, LAT, LON, TEST_SCENARIO, TRAIN_SCENARIOS,
    calendar_layout, indices_xclim, official_file, rnNSE, score_indices, skill_summary, write_json,
)
from climx_native import SCORED_DAILY_VARIABLES
from annual_partitions import equivalent_annual_indices
from future_model import (
    VARIANTS, AnalogPlan, ClimateState, analog_plan, calibrate_cohort, daily_bank,
    estimate_tile_moments, learn_gmst, project_field,
)
from future_runner import DIMENSIONS, projected_calendar

BLOCK = 16
LITE = WORK / "data/lite"


@dataclass(frozen=True)
class ProjectionTile:
    row: int
    columns: tuple[int, ...]
    training: tuple[str, ...]
    state: ClimateState
    plan: AnalogPlan
    variant: str
    ensemble_batch: int


def native_positions(positions: np.ndarray) -> np.ndarray:
    return (positions[:, None] * BLOCK + np.arange(BLOCK)).ravel()


def grid_matches(ds: xr.Dataset) -> None:
    np.testing.assert_allclose(np.asarray(LAT).reshape(-1, BLOCK).mean(axis=1), ds.lat, atol=1e-5, rtol=0)
    np.testing.assert_allclose(np.asarray(LON).reshape(-1, BLOCK).mean(axis=1), ds.lon, atol=1e-5, rtol=0)


def project_coarsened(job: ProjectionTile) -> tuple[int, tuple[int, ...], xr.Dataset]:
    lat, lon = native_positions(np.array([job.row])), native_positions(np.array(job.columns))
    lons = len(job.columns)
    calendar = projected_calendar()
    years, days, months = calendar_layout(calendar)
    target = job.state.projected[years]

    with xr.open_dataset(official_file(LITE, "hist_train_1932_2014")) as reference:
        grid_matches(reference)
        history = reference.isel(forcing_scenario=0, lat=[job.row], lon=list(job.columns))[
            ["tasmin", "tasmax", "pr"]
        ].sel(time=slice("1961", "1990")).load()
    indices_xclim._PERCENTILE_CACHE.clear()
    moments = estimate_tile_moments(STAT_ROOT, job.training, job.state, lat, lon)
    sources = {name: daily_bank(STAT_ROOT, job.plan, name, lat, lon) for name in SCORED_DAILY_VARIABLES}
    offsets = calibrate_cohort(sources, job.plan, moments) if job.variant == "calibrated_spread" else None
    spread = job.variant.endswith("spread")
    ensemble = job.plan.assignments.shape[1]
    total = None
    for first in range(0, ensemble, job.ensemble_batch):
        selected = job.plan.assignments[years, first:first + job.ensemble_batch].T
        donor = job.plan.states[selected]
        daily = xr.Dataset(coords={"time": calendar.values, "lat": history.lat, "lon": history.lon})
        tas = None
        for name in SCORED_DAILY_VARIABLES:
            field = project_field(name, sources[name], selected, days, months, donor, target, moments, spread, offsets)
            if name == "tas":
                tas = field
            elif name == "tasmin":
                np.minimum(field, tas, out=field)
            elif name == "tasmax":
                np.maximum(field, tas, out=field)
                del tas
            coarse = field.reshape(len(selected), len(years), 1, BLOCK, lons, BLOCK).mean(axis=(3, 5))
            daily[name] = (DIMENSIONS, coarse)
            del field
        values = equivalent_annual_indices(daily, history, group_years=85)
        subtotal = values.fillna(0).astype(np.float64).sum(dim="realization")
        total = subtotal if total is None else total + subtotal
    return job.row, job.columns, (total / ensemble).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TRAIN_SCENARIOS)
    parser.add_argument("--training", nargs="+", choices=TRAIN_SCENARIOS, required=True)
    parser.add_argument("--lite-forcing-training", nargs="+", choices=TRAIN_SCENARIOS, default=())
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ensemble", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--block-columns", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.target in (*args.training, *args.lite_forcing_training):
        parser.error("The held-out scenario may only be scored")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    training = tuple(args.training)
    state = learn_gmst(training, args.target, lite_forcing_training=tuple(args.lite_forcing_training))
    plan = analog_plan(state, training, args.ensemble, matched=args.variant.startswith("matched"))
    mask, _ = rnNSE._decode_mask()
    land = (mask >= 0).reshape(12, BLOCK, 18, BLOCK).any(axis=(1, 3))
    jobs = []
    for i, row in enumerate(land):
        use = np.flatnonzero(row)
        for first in range(0, len(use), args.block_columns):
            jobs.append(ProjectionTile(i, tuple(use[first:first + args.block_columns]), training, state, plan,
                                       args.variant, 2))
    with xr.open_dataset(WORK / "improvement/lite-validation-16" / f"{args.target}_lite_truth_indices.nc") as file:
        truth = file.load().fillna(0)
    combined = xr.zeros_like(truth)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        if args.smoke:
            jobs = jobs[:1]
        for n, future in enumerate(as_completed(pool.submit(project_coarsened, j) for j in jobs), start=1):
            row, columns, projected = future.result()
            for name in CLIMX_INDEX_COLUMNS:
                combined[name].values[:, row, list(columns)] = projected[name].transpose("time", "lat", "lon").values[:, 0]
            if n % 4 == 0 or n == len(jobs):
                logging.info("%s %s %d/%d block groups completed | %.1fs", args.target, args.variant, n, len(jobs),
                             time.perf_counter() - started)
    if args.smoke:
        return
    prior = json.loads((WORK / "improvement/lite-validation-16/verified_validation.json").read_text())[args.target]["analog"]
    scores = score_indices(truth, combined)
    record = {"target": args.target, "training": list(training), "variant": args.variant,
              "lite_forcing_training": list(args.lite_forcing_training),
              "ensemble": args.ensemble, "donors": list(plan.entries),
              "evaluation": "official 16×16 daily block means, scored on the lite held-out scenario",
              "land_coarse_blocks": int(land.sum()), "variant_scores": scores, "variant_summary": skill_summary(scores),
              "v1_lite_scores": prior, "v1_lite_summary": skill_summary(prior),
              "elapsed_seconds": time.perf_counter() - started}
    write_json(args.out / "run.json", record)
    combined.to_netcdf(args.out / "lightweight_evaluation_indices.nc")
    logging.info("%s %s: %s vs previous lite %s", args.target, args.variant, record["variant_summary"], record["v1_lite_summary"])


if __name__ == "__main__":
    main()
