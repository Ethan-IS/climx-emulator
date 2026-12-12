"""Compare daily calibration methods and generate an official ClimX native submission."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
import hashlib
import json
import logging
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from prepare_thresholds import LITE, LITE_STAGE, NATIVE, NATIVE_STAGE, TRAIN_SCENARIOS, WORK, YEARS
from calibrate_daily import FIELDS, MEAN_METHODS, SUPPORTED_METHODS, Months, WeatherMoments, correct_days, fit_adjustments
from annual_partitions import equivalent_annual_indices
from climx_analog import (
    CLIMX_INDEX_COLUMNS, LAT, LON, RELEASE, TEST_SCENARIO, VARIABLES,
    calendar_layout, indices_xclim, official_file, rnNSE, score_indices, skill_summary,
    write_json, write_kaggle_submission_parquet,
)
from climx_native import DEFAULT_CACHE, HISTORICAL_SUFFIX, SCORED_DAILY_VARIABLES, sampled_score, write_native_reference
from future_model import learn_gmst
from future_runner import DIMENSIONS, projected_calendar, write_indices
from index_cache import complete_tile, validate_cache, validate_control
from model_v3 import STRATEGIES, DailyTileModel, ancillary_sources, forecast_field, plan_members, train_tile
from project_monthly import project_monthly
from run_v3 import WorkTile, files_to_dataset, grid, history_for, official_native_truth
from verify_parquet import check as verify_parquet


CHANGED_INDICES = {
    # The monotone adjustments are identity at the frost, summer-day and 1 mm wet-day thresholds.
    "tasmin": ("TNn", "TR", "CSDI"),
    "tasmax": ("TXx", "ID", "WSDI"),
    "pr": ("Rx5day", "R95p", "R10mm", "SDII"),
}
VARIANTS = {
    "control": {},
    "temperature-mean": {"tasmin": "mean", "tasmax": "mean"},
    "temperature-frequency": {"tasmin": "probability", "tasmax": "probability"},
    "rain-frequency": {"pr": "probability"},
    "rain-conservative": {"pr": "conservative"},
    "night-seasonal-mean": {"tasmin": "seasonal-mean"},
    "night-seasonal-frequency": {"tasmin": "seasonal-frequency"},
    "night-distribution": {"tasmin": "distribution"},
    "rain-strong": {"pr": "strong"},
    "rain-seasonal": {"pr": "seasonal-frequency"},
}
BASENAME = "submission_climx_native_v4.parquet"


@dataclass(frozen=True)
class WeatherTile:
    core: WorkTile
    comparisons: dict[str, dict[str, str]]
    final: bool
    previous_indices: Path | None = None
    monthly_projection: bool = False


def weather_batch(tile: WorkTile, model: DailyTileModel, layout: tuple[np.ndarray, ...],
                  start: int, fields: tuple[str, ...], ancillary: bool,
                  monthly: Months | None = None) -> dict[str, np.ndarray]:
    years, days, months = layout
    strategy = tile.options[0]
    plan = tile.plans[strategy.name]
    selected = plan.assignments[years, start:start + tile.batch].T
    donor, target = plan.states[selected], tile.state.projected[years]
    names = VARIABLES if ancillary else fields
    values = {}
    for name in names:
        if monthly:
            forecast = project_monthly(name, model, selected, days, months, years, donor, target, monthly)
        else:
            forecast = forecast_field(name, model, selected, days, months, years, donor, target)
        if ancillary and not np.isfinite(forecast).all():
            raise ValueError(f"Non-finite daily {name} at latitude row {tile.first_row}")
        if name in fields:
            values[name] = forecast
    if "tasmin" in values:
        np.minimum(values["tasmin"], values["tas"], out=values["tasmin"])
    if "tasmax" in values:
        np.maximum(values["tasmax"], values["tas"], out=values["tasmax"])
    return values


def estimate_corrections(job: WeatherTile, model: DailyTileModel, layout: tuple[np.ndarray, ...],
                         calendar: Months) -> dict[tuple[str, str], np.ndarray]:
    tile = job.core
    methods = {name: tuple(dict.fromkeys(change[name] for change in job.comparisons.values() if name in change))
               for name in FIELDS}
    active = {name: kinds for name, kinds in methods.items() if kinds}
    if not active:
        return {}
    members = tile.options[0].members
    counts = tuple(name for name, kinds in active.items() if set(kinds) - MEAN_METHODS)
    means = tuple(name for name, kinds in active.items() if set(kinds) & MEAN_METHODS)
    include_temperature = bool(set(active) & {"tasmin", "tasmax"})
    fields = tuple(name for name in SCORED_DAILY_VARIABLES
                   if name in active or (name == "tas" and include_temperature))
    moments = WeatherMoments.create(counts, means, (len(tile.latitude), len(tile.longitude)))
    for start in range(0, members, tile.batch):
        values = weather_batch(tile, model, layout, start, fields, ancillary=False,
                               monthly=calendar if job.monthly_projection else None)
        moments.add(values, calendar)
    return fit_adjustments(tile.root, tile.training, tile.state, model, calendar, moments, members,
                           tile.latitude_slots, tile.longitude_slots, active)


def columns_for(changes: dict[str, str]) -> tuple[str, ...]:
    adjusted = {index for name in changes for index in CHANGED_INDICES[name]}
    return tuple(index for index in CLIMX_INDEX_COLUMNS if index in adjusted)


def run_tile(job: WeatherTile) -> dict:
    tile = job.core
    started = time.perf_counter()
    stem = f"tile-{tile.first_row:03d}"
    destinations = {name: tile.output / f"{stem}-{name}.nc" for name in job.comparisons}
    pending = {name: changes for name, changes in job.comparisons.items() if not destinations[name].is_file()}
    truth_path = tile.output / f"{stem}-truth.nc"
    if not pending and (not tile.validation or not tile.native or truth_path.is_file()):
        return {"row": tile.first_row, "seconds": 0.}
    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    strategy = tile.options[0]
    if pending:
        plan = tile.plans[strategy.name]
        model = train_tile(tile.root, tile.training, tile.state, plan, strategy, tile.latitude_slots,
                           tile.longitude_slots, ancillary_training=tile.ancillary_training,
                           include_ancillary=job.final)
        active = replace(job, comparisons=pending)
        corrections = estimate_corrections(active, model, layout, months)
        correction_time = time.perf_counter() - started
        coord = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
        totals = {}
        for start in range(0, strategy.members, tile.batch):
            baseline = weather_batch(tile, model, layout, start, SCORED_DAILY_VARIABLES, ancillary=job.final,
                                     monthly=months if job.monthly_projection else None)
            for name, changes in pending.items():
                fields = dict(baseline)
                for field, method in changes.items():
                    fields[field] = correct_days(baseline[field], corrections[field, method], field, months,
                                                 baseline["tas"])
                    if job.final and not np.isfinite(fields[field]).all():
                        raise ValueError(f"Invalid corrected daily {field} at latitude row {tile.first_row}")
                whole = (job.final and job.previous_indices is None) or name == "joint" or not changes
                columns = CLIMX_INDEX_COLUMNS if whole else columns_for(changes)
                daily = xr.Dataset({field: (DIMENSIONS, value) for field, value in fields.items()}, coords=coord)
                indices = equivalent_annual_indices(daily, history, group_years=tile.index_years, columns=columns)
                subtotal = indices.fillna(0).astype(np.float64).sum(dim="realization")
                totals[name] = subtotal if start == 0 else totals[name] + subtotal
                del fields, daily, indices
            del baseline
        for name, total in totals.items():
            prediction = (total / strategy.members).astype(np.float32)
            if job.previous_indices is not None:
                prediction = complete_tile(prediction, job.previous_indices / f"{stem}-gated64.nc")
            write_indices(prediction, destinations[name])
    else:
        correction_time = 0.
    if tile.native and tile.validation and not truth_path.is_file():
        write_indices(official_native_truth(tile, history, calendar), truth_path)
    return {"row": tile.first_row, "seconds": time.perf_counter() - started,
            "before_indices_seconds": correction_time}


def args_for_run() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resolution", choices=("lite", "native"))
    parser.add_argument("target", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO))
    parser.add_argument("--train", nargs="+", choices=TRAIN_SCENARIOS)
    parser.add_argument("--extra-forcing", nargs="+", choices=TRAIN_SCENARIOS, default=[])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS,
                        default=["control", "temperature-mean", "temperature-frequency",
                                 "rain-frequency", "rain-conservative"])
    parser.add_argument("--calibration", nargs="+", default=[])
    parser.add_argument("--members", type=int, default=64)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tile", type=int, default=4)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--index-years", type=int, default=43)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-control", type=Path)
    parser.add_argument("--reuse-native-indices", type=Path)
    parser.add_argument("--monthly-projection", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.train = tuple(args.train or (case for case in TRAIN_SCENARIOS if case != args.target))
    if set(args.train) & (set(args.extra_forcing) | {args.target}) or args.target in args.extra_forcing:
        parser.error("Keep the held-out scenario out of training")
    if min(args.members, args.workers, args.tile, args.batch, args.index_years) < 1:
        parser.error("Expected positive ensemble and tile settings")
    changes = {}
    for option in args.calibration:
        name, _, method = option.partition("=")
        if method not in SUPPORTED_METHODS.get(name, ()) or name in changes:
            parser.error(f"Invalid or repeated daily calibration {option}")
        changes[name] = method
    if args.target == TEST_SCENARIO:
        if args.resolution != "native" or not changes or args.reuse_control:
            parser.error("Use explicit native daily calibrations for the official forecast")
        args.comparisons = {"v4": changes}
    else:
        if args.reuse_native_indices or "control" not in args.variants:
            parser.error("Held-out comparisons must include their V3 control")
        args.comparisons = {"control": {}, "joint": changes} if changes else {name: VARIANTS[name] for name in args.variants}
    return args


def get_results(args: argparse.Namespace, tiles: int, lat: np.ndarray, lon: np.ndarray) -> dict:
    final = args.target == TEST_SCENARIO
    if final:
        prediction = files_to_dataset(args.out, "v4", tiles)
        if dict(prediction.sizes) != {"time": 86, "lat": 192, "lon": 288}:
            raise ValueError(f"Unexpected main-track grid {prediction.sizes}")
        np.testing.assert_allclose(prediction.lat, LAT, atol=1e-5, rtol=0)
        np.testing.assert_allclose(prediction.lon, LON, atol=1e-5, rtol=0)
        output = write_kaggle_submission_parquet(prediction, args.out / BASENAME, compression="zstd")
        return {"file": verify_parquet(output)}
    result = {}
    native = args.resolution == "native"
    reference = args.reuse_control or args.out
    if native:
        truth = files_to_dataset(reference, "truth", tiles)
        mask, _ = rnNSE._decode_mask()
        sampled = mask[lat[:, None], lon]
        result["sample_land_cells"] = int(np.count_nonzero(sampled >= 0))
        result["sample_land_regions"] = int(len(np.unique(sampled[sampled >= 0])))
    else:
        source = WORK / "improvement/lite-validation-16" / f"{args.target}_lite_truth_indices.nc"
        with xr.open_dataset(source) as stored:
            truth = stored[list(CLIMX_INDEX_COLUMNS)].load().fillna(0)
    control = files_to_dataset(reference, "control", tiles)
    result["scores"] = {}
    for name, changes in args.comparisons.items():
        if name == "joint":
            prediction = files_to_dataset(args.out, name, tiles)
        elif changes:
            modified = files_to_dataset(args.out, name, tiles)
            # Only for validation. Each affected official index is independently computed from its daily field.
            prediction = control.assign({index: modified[index] for index in columns_for(changes)})
        else:
            prediction = control
        values = sampled_score(truth, prediction, lat, lon) if native else score_indices(truth, prediction)
        result["scores"][name] = {"indices": values, "summary": skill_summary(values)}
        logging.info("%s %s %s", args.target, name, skill_summary(values))
    return result


def main() -> None:
    started = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = args_for_run()
    native = args.resolution == "native"
    final = args.target == TEST_SCENARIO
    root = NATIVE_STAGE if native else LITE_STAGE
    lat, lon, lat_slots, lon_slots = grid(root, args.train[0], native, not final)
    if args.smoke:
        lat, lon, lat_slots, lon_slots = lat[:2], lon[:4], lat_slots[:2], lon_slots[:4]
    if native:
        write_native_reference(official_file(NATIVE, HISTORICAL_SUFFIX), DEFAULT_CACHE, 12)
    state = learn_gmst(args.train, args.target, native=root, lite=LITE,
                       lite_forcing_training=tuple(args.extra_forcing))
    auxiliary = ancillary_sources(root, args.train)
    strategy = replace(STRATEGIES["gated64"], members=args.members)
    plan = plan_members(state, args.train, strategy)
    args.out.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    paths = (script, script.with_name("calibrate_daily.py"), script.with_name("index_cache.py"),
             script.with_name("project_monthly.py"),
             script.with_name("prepare_thresholds.py"), WORK / "improvement/annual_partitions.py",
             WORK / "improvement-v3/model_v3.py", WORK / "improvement-v2/future_model.py")
    manifest = {
        "release": RELEASE, "target": args.target, "resolution": args.resolution,
        "train": list(args.train), "forcing_only_training": args.extra_forcing,
        "ancillary_training": list(auxiliary), "tile_size": args.tile, "members": args.members,
        "batch": args.batch, "index_years": args.index_years, "comparison": args.comparisons,
        "latitude_indices": lat_slots.tolist(), "longitude_indices": lon_slots.tolist(), "smoke": args.smoke,
        "reuse_invariant_indices": args.reuse_native_indices is not None,
        "monthly_projection": args.monthly_projection,
        "sources": {str(path.relative_to(WORK)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    }
    config = args.out / "configuration.json"
    if config.exists() and json.loads(config.read_text()) != manifest:
        raise ValueError("The existing output was generated with different model settings")
    if args.reuse_control:
        validate_control(args.reuse_control, manifest, state, plan)
    if args.reuse_native_indices:
        validate_cache(args.reuse_native_indices, manifest, state, plan)
    write_json(config, manifest)
    np.savez_compressed(args.out / "emulator_parameters.npz", forecast_gmst_kelvin=state.projected,
                        donor_sources=[name for name, _ in plan.entries], donor_years=[year for _, year in plan.entries],
                        donor_states=plan.states, assignments=plan.assignments, **state.corrections)
    jobs = []
    active_variants = {name: changes for name, changes in args.comparisons.items()
                       if not args.reuse_control or name != "control"}
    for first in range(0, len(lat), args.tile):
        rows = slice(first, first + args.tile)
        tile = WorkTile(root, args.out, lat_slots[rows], lon_slots, lat[rows], lon, args.target, args.train,
                        auxiliary, (strategy,), state, {strategy.name: plan}, first, args.batch, native,
                        not final and not args.smoke and not args.reuse_control, args.index_years)
        jobs.append(WeatherTile(tile, active_variants, final, args.reuse_native_indices, args.monthly_projection))
    logging.info("%s %s weather started for %d tiles", args.resolution, args.target, len(jobs))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        active = [pool.submit(run_tile, job) for job in jobs]
        for count, item in enumerate(as_completed(active), 1):
            report = item.result()
            if count % 4 == 0 or count == len(jobs):
                logging.info("%s %d/%d tiles in %.1fs %s", args.target, count, len(jobs),
                             time.perf_counter() - started, report)
    if not args.smoke:
        results = get_results(args, len(jobs), lat_slots, lon_slots)
        results.update({"configuration": manifest, "elapsed_seconds": time.perf_counter() - started})
        write_json(args.out / "run.json", results)


if __name__ == "__main__":
    main()
