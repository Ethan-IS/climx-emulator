"""Validate native daily emulators on entire held-out SSPs or export the main track."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import logging
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from native_inputs import SAMPLE_LAT, SAMPLE_LON, STAT_ROOT, WORK
from climx_analog import (
    LAT, LON, RELEASE, SEED, TEST_SCENARIO, TRAIN_SCENARIOS, VARIABLES,
    calendar_layout, indices_xclim, load_local, official_file, rnNSE, skill_summary,
    write_json, write_kaggle_submission_parquet,
)
from climx_native import (
    DEFAULT_CACHE, SCORED_DAILY_VARIABLES, Tile, annual_by_batches, make_history_tile,
    make_weights, merge_tiles as merge_v1, sampled_score, write_native_reference,
)
from annual_partitions import equivalent_annual_indices
from future_model import (
    VARIANTS, YEARS, AnalogPlan, ClimateState, analog_plan, calibrate_cohort, daily_bank,
    estimate_tile_moments, learn_gmst, project_field,
)
from verify_parquet import check as verify_parquet

DIMENSIONS = ("realization", "time", "lat", "lon")
CALENDAR_DAYS = len(YEARS) * 365 - 1


@dataclass(frozen=True)
class Job:
    tile: Tile
    training: tuple[str, ...]
    state: ClimateState
    plans: dict[str, AnalogPlan]
    variants: tuple[str, ...]
    truth: bool
    baseline: bool


def projected_calendar() -> xr.DataArray:
    dates = xr.date_range(
        "2015-01-01 12:00:00", periods=CALENDAR_DAYS, freq="D",
        calendar="noleap", use_cftime=True,
    )
    return xr.DataArray(dates, dims="time", name="time")


def daily_coordinates(calendar: xr.DataArray, history: xr.Dataset) -> dict:
    return {"time": calendar.values, "lat": history.lat, "lon": history.lon}


def accumulate_indices(
    job: Job, calendar: xr.DataArray, history: xr.Dataset, statistics_root: Path = STAT_ROOT,
) -> tuple[dict[str, xr.Dataset], dict[str, float]]:
    years, days, months = calendar_layout(calendar)
    lat = np.asarray(job.tile.latitude_indices)
    lon = np.asarray(job.tile.longitude_indices)
    moments = estimate_tile_moments(statistics_root, job.training, job.state, lat, lon)
    target = job.state.projected[years]
    projected, peaks = {}, {}
    for plan_key, plan in job.plans.items():
        variants = tuple(
            variant for variant in job.variants
            if ("matched" if variant.startswith("matched") else "fixed") == plan_key
        )
        if not variants:
            continue
        ensemble = plan.assignments.shape[1]
        analogs = {name: daily_bank(statistics_root, plan, name, lat, lon) for name in VARIABLES}
        for variant in variants:
            total = None
            spread = variant.endswith("spread")
            offsets = calibrate_cohort(analogs, plan, moments) if variant == "calibrated_spread" else None
            peak = 0.0
            for first in range(0, ensemble, job.tile.member_batch):
                members = slice(first, first + job.tile.member_batch)
                selected = plan.assignments[years, members].T
                daily = xr.Dataset(coords=daily_coordinates(calendar, history))
                for name, bank in analogs.items():
                    weather = project_field(
                        name, bank, selected, days, months, plan.states[selected], target, moments, spread, offsets,
                    )
                    if not np.isfinite(weather).all():
                        raise ArithmeticError(f"Non-finite {name} in {variant} at latitude {lat[0]}")
                    if name in SCORED_DAILY_VARIABLES:
                        daily[name] = (DIMENSIONS, weather)
                np.minimum(daily.tasmin.values, daily.tas.values, out=daily.tasmin.values)
                np.maximum(daily.tasmax.values, daily.tas.values, out=daily.tasmax.values)
                peak = max(peak, float(daily.pr.max().item()) * 86400.0)
                indices = equivalent_annual_indices(daily, history, group_years=20)
                sum_members = indices.fillna(0).astype(np.float64).sum(dim="realization")
                total = sum_members if total is None else total + sum_members
            projected[variant] = (total / ensemble).astype(np.float32)
            peaks[variant] = peak
        del analogs
    return projected, peaks


def observed_indices(job: Job, calendar: xr.DataArray, history: xr.Dataset) -> xr.Dataset:
    folder = STAT_ROOT / job.tile.target
    start = job.tile.sparse_start
    stop = start + len(job.tile.latitude_indices)
    daily = {}
    for name in SCORED_DAILY_VARIABLES:
        with_array = np.load(folder / f"{name}_truth.npy", mmap_mode="r")
        daily[name] = (DIMENSIONS, with_array[None, :, start:stop, :])
    raw = xr.Dataset(daily, coords=daily_coordinates(calendar, history))
    return equivalent_annual_indices(raw, history, group_years=85).squeeze("realization", drop=True)


def write_indices(dataset: xr.Dataset, path: Path) -> None:
    pending = path.with_suffix(".tmp.nc")
    dataset.to_netcdf(pending, engine="h5netcdf")
    pending.replace(path)


def run_tile(job: Job) -> dict:
    started = time.perf_counter()
    tile = job.tile
    stem = f"tile-{tile.latitude_indices[0]:03d}"
    completion = tile.out / f"{stem}.json"
    names = (*job.variants, *(("truth",) if job.truth else ()), *(("v1",) if job.baseline else ()))
    paths = {name: tile.out / f"{stem}-{name}.nc" for name in names}
    if completion.is_file() and all(path.is_file() for path in paths.values()):
        return json.loads(completion.read_text())
    indices_xclim._PERCENTILE_CACHE.clear()
    reference = json.loads((tile.cache / "reference.json").read_text())
    lat = np.asarray(reference["latitude"])[list(tile.latitude_indices)]
    lon = np.asarray(reference["longitude"])[list(tile.longitude_indices)]
    calendar = projected_calendar()
    history = make_history_tile(tile, lat, lon, reference["reference_time_size"])
    forecasts, peaks = accumulate_indices(job, calendar, history)
    for variant, indices in forecasts.items():
        write_indices(indices, paths[variant])
    if job.truth:
        write_indices(observed_indices(job, calendar, history), paths["truth"])
    if job.baseline:
        with np.load(tile.weights) as saved:
            weights = {name: saved[name] for name in saved.files}
        fitted, peak = annual_by_batches(tile, calendar, history, lat, lon, weights, weights["assignments"])
        write_indices(fitted, paths["v1"])
        peaks["v1"] = peak
    status = {"seconds": time.perf_counter() - started, "latitude_start_index": int(tile.latitude_indices[0]),
              "peak_mm_per_day": peaks}
    write_json(completion, status)
    return status


def merge(out: Path, variant: str, count: int) -> xr.Dataset:
    files = sorted(out.glob(f"tile-*-{variant}.nc"))
    if len(files) != count:
        raise RuntimeError(f"Expected {count} completed tiles for {variant}, found {len(files)}")
    items = []
    for path in files:
        with xr.open_dataset(path) as item:
            items.append(item.load())
    merged = xr.concat(items, dim="lat")
    np.testing.assert_array_equal(merged.time.dt.year.values, YEARS)
    return merged


def global_diagnostic(projected: np.ndarray, observed: np.ndarray | None) -> dict:
    result = {"warming_last10_minus_first10": float(projected[-10:].mean() - projected[:10].mean())}
    if observed is not None:
        error = projected - observed
        result.update(
            observed_warming_last10_minus_first10=float(observed[-10:].mean() - observed[:10].mean()),
            annual_rmse_kelvin=float(np.sqrt(np.mean(error ** 2))),
            average_bias_kelvin=float(error.mean()),
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--v1-dir", type=Path)
    parser.add_argument("--native-training", nargs="+", choices=TRAIN_SCENARIOS)
    parser.add_argument("--lite-forcing-training", nargs="+", choices=TRAIN_SCENARIOS, default=(),
                        help="Use these additional SSPs to fit the global warming response only")
    parser.add_argument("--block-fold", type=int, choices=(0, 1),
                        help="Hold out alternating five-year blocks within the target scenario")
    parser.add_argument("--ensemble", type=int, default=12)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--tile", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if not 3 <= args.ensemble <= 28 or min(args.batch, args.workers, args.tile) < 1:
        parser.error("Use positive worker, tile and batch sizes and an ensemble of 3 to 28")
    validation = args.target != TEST_SCENARIO
    blocked = args.block_fold is not None
    if not validation and len(args.variants) != 1:
        parser.error("Export one selected daily emulator")
    if args.v1_dir and (not validation or args.smoke):
        parser.error("Reuse the v1 comparison only on the complete validation sampling grid")
    if blocked and (not validation or args.smoke or args.native_training is not None):
        parser.error("Block folds require a native training scenario and use its complementary years only")
    if blocked and args.v1_dir is None:
        parser.error("Provide the full-scenario v1 reference for block folds")
    if blocked:
        training = (args.target,)
        heldout = ((YEARS - YEARS[0]) // 5) % 2 == args.block_fold
    else:
        training = tuple(args.native_training or (name for name in TRAIN_SCENARIOS if name != args.target))
        heldout = np.ones(len(YEARS), dtype=bool)
        if args.target in training:
            parser.error("Remove the target scenario from scenario-holdout training")
    if args.smoke:
        training = tuple(name for name in training if (STAT_ROOT / name / "manifest.json").is_file())
    if not training:
        parser.error("No staged scenarios")
    lite_forcing_training = tuple(dict.fromkeys(args.lite_forcing_training))
    if set(lite_forcing_training).intersection((*training, args.target)):
        parser.error("Use additional public training scenarios for the coarse global forcing response")
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    lite = WORK / "data/lite"
    native = WORK / "data/native"
    variant_names = tuple(dict.fromkeys(args.variants))
    signature = {
        "dataset_revision": RELEASE, "target": args.target, "training": list(training),
        "lite_forcing_training": list(lite_forcing_training),
        "heldout_calendar_years": YEARS[heldout].tolist() if validation else [], "block_fold": args.block_fold,
        "variants": list(variant_names), "ensemble": args.ensemble, "seed": SEED,
        "latitude_rows_per_tile": args.tile, "batch_size": args.batch, "smoke_only": args.smoke,
        "reuse_v1": None if args.v1_dir is None else str(args.v1_dir.resolve()),
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("future_runner.py", "future_model.py", "native_inputs.py")
        },
    }
    marker = args.out / "configuration.json"
    if marker.exists() and json.loads(marker.read_text()) != signature:
        raise ValueError("Existing tiles have different settings or source. Use a new output directory.")
    write_json(marker, signature)
    reference = write_native_reference(
        official_file(native, "hist_train_1932_2014"), DEFAULT_CACHE, 12,
    )
    with xr.open_dataset(official_file(lite, (
        f"train_{args.target}" if validation else f"test_forcings_{args.target}"
    ))) as official:
        np.testing.assert_array_equal(official.time.values, projected_calendar().values)
    state = learn_gmst(training, args.target, training_years=~heldout if blocked else None,
                       lite_forcing_training=lite_forcing_training)
    plans = {}
    if any(not name.startswith("matched") for name in variant_names):
        plans["fixed"] = analog_plan(state, training, args.ensemble, matched=False)
    if any(name.startswith("matched") for name in variant_names):
        plans["matched"] = analog_plan(state, training, args.ensemble, matched=True)
    state_record = {"target_kelvin": state.projected, **state.corrections}
    for key, plan in plans.items():
        if blocked and any(heldout[year - YEARS[0]] for _, year in plan.entries):
            raise ArithmeticError("Holdout-year weather in the daily analog bank")
        state_record[f"{key}_indices"] = plan.assignments
        state_record[f"{key}_scenario"] = np.array([name for name, _ in plan.entries])
        state_record[f"{key}_year"] = np.array([year for _, year in plan.entries])
        state_record[f"{key}_donor_kelvin"] = plan.states
    np.savez_compressed(args.out / "daily_emulator_parameters.npz", **state_record)
    warming = global_diagnostic(state.projected, state.holdout_observed)
    logging.info("%s forcing model using %s | %s", args.target, training, warming)

    compare = validation and not args.smoke
    baseline_tile = compare and args.v1_dir is None
    weights = args.out / "v1_parameters.npz"
    if baseline_tile and not weights.exists():
        make_weights(load_local(lite), reference, args.target, training, weights, "v2-validation")
    lat, lon = (SAMPLE_LAT, SAMPLE_LON) if validation else (np.arange(len(LAT)), np.arange(len(LON)))
    if args.smoke:
        lat, lon = lat[:args.tile], lon[:4]
    jobs = []
    for first in range(0, len(lat), args.tile):
        tile = Tile(
            DEFAULT_CACHE, weights, args.out, args.target, tuple(lat[first:first + args.tile]),
            tuple(lon), first, False, args.batch, .65,
        )
        jobs.append(Job(tile, training, state, plans, variant_names, compare and args.v1_dir is None, baseline_tile))
    tile_start = time.perf_counter()
    completed = []
    if args.smoke:
        completed.append(run_tile(jobs[0]))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for i, future in enumerate(as_completed(pool.submit(run_tile, job) for job in jobs), start=1):
                result = future.result()
                completed.append(result)
                if i % 4 == 0 or i == len(jobs):
                    logging.info("%s %d/%d tiles | last tile %.1fs | %.1fs elapsed", args.target, i, len(jobs),
                                 result["seconds"], time.perf_counter() - tile_start)
    tile_seconds = time.perf_counter() - tile_start
    models = {variant: merge(args.out, variant, len(jobs)) for variant in variant_names}
    record = {
        "configuration": signature, "global_temperature": warming, "tile_seconds": tile_seconds,
        "realizations": args.ensemble,
        "peak_mm_per_day": {
            name: max(item["peak_mm_per_day"][name] for item in completed)
            for name in completed[0]["peak_mm_per_day"]
        },
    }
    if compare:
        if args.v1_dir is None:
            truth = merge(args.out, "truth", len(jobs))
            models["v1"] = merge(args.out, "v1", len(jobs))
        else:
            truth = merge_v1(args.v1_dir, "-truth.nc")
            models["v1"] = merge_v1(args.v1_dir, ".nc")
        region_mask, _ = rnNSE._decode_mask()
        land = region_mask[lat[:, None], lon]
        record["land_cells"] = int(np.count_nonzero(land >= 0))
        record["land_regions"] = int(len(np.unique(land[land >= 0])))
        record["scores"] = {}
        for name, model in models.items():
            scores = sampled_score(truth.isel(time=heldout), model.isel(time=heldout), lat, lon)
            record["scores"][name] = {"summary": skill_summary(scores), "indices": scores}
            logging.info("%s %s %s", args.target, name, record["scores"][name]["summary"])
    elif not args.smoke:
        result = models[variant_names[0]]
        if dict(result.sizes) != dict(time=86, lat=192, lon=288):
            raise ValueError(f"Unexpected submission dimensions {dict(result.sizes)}")
        np.testing.assert_allclose(result.lat.values, LAT, atol=1e-5, rtol=0)
        np.testing.assert_allclose(result.lon.values, LON, atol=1e-5, rtol=0)
        file = write_kaggle_submission_parquet(
            result, args.out / "submission_climx_native_v2.parquet", compression="zstd",
        )
        record["verification"] = verify_parquet(file)
        write_json(args.out / "verified_submission.json", record["verification"])
    record["elapsed_seconds"] = time.perf_counter() - started
    write_json(args.out / "run.json", record)
    logging.info("%s completed in %.1fs", args.target, record["elapsed_seconds"])


if __name__ == "__main__":
    main()
