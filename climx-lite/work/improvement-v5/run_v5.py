"""Evaluate weather calibrations against V4 and generate the main-track indices."""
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

from weather_moments import WORK, summarize_field
from calibrate_v5 import CALIBRATIONS, FIELDS_FOR, RAIN_MODES, apply_rain, apply_temperature, fit_weather_changes
from prepare_thresholds import LITE, LITE_STAGE, NATIVE, NATIVE_STAGE, TRAIN_SCENARIOS
from annual_partitions import equivalent_annual_indices
from calibrate_daily import Months, correct_days
from climx_analog import (
    CLIMX_INDEX_COLUMNS, LAT, LON, RELEASE, TEST_SCENARIO, calendar_layout, indices_xclim,
    official_file, rnNSE, score_indices, skill_summary, write_json, write_kaggle_submission_parquet,
)
from climx_native import DEFAULT_CACHE, HISTORICAL_SUFFIX, SCORED_DAILY_VARIABLES, sampled_score, write_native_reference
from future_model import AnalogPlan, ClimateState, learn_gmst
from future_runner import DIMENSIONS, projected_calendar, write_indices
from index_cache import complete_tile
from model_v3 import STRATEGIES, ancillary_sources, plan_members, train_tile
from run_v4 import WeatherTile, WorkTile, estimate_corrections, files_to_dataset, grid, history_for, weather_batch
from verify_parquet import check as verify_parquet


BASENAME = "submission_climx_native_v5.parquet"
INDICES_BY_FIELD = {
    "pr": ("Rx5day", "R95p", "R10mm", "SDII", "CDD", "CWD"),
    "tasmin": ("TNn", "TR", "FD", "CSDI"),
    "tasmax": ("TXx", "SU", "ID", "WSDI"),
}
V4_METHODS = {"tasmin": "distribution", "tasmax": "probability", "pr": "probability"}


@dataclass(frozen=True)
class Comparison:
    name: str
    options: tuple[str, ...]

    @property
    def fields(self) -> set[str]:
        return {FIELDS_FOR[option] for option in self.options}

    @property
    def columns(self) -> tuple[str, ...]:
        changed = {column for field in self.fields for column in INDICES_BY_FIELD[field]}
        return tuple(column for column in CLIMX_INDEX_COLUMNS if column in changed)

    @property
    def anchored_rain_indices(self) -> dict[float, tuple[str, ...]]:
        modes = set(self.options).intersection(RAIN_MODES)
        unchanged = {}
        if modes and modes <= {"storm-excess", "wet-intensity"}:
            unchanged[1.] = ("CDD", "CWD")
        if modes and "wet-intensity" not in modes:
            unchanged[10.] = ("R10mm",)
        return unchanged


@dataclass(frozen=True)
class WeatherExperiment:
    tile: WorkTile
    variants: tuple[Comparison, ...]
    reference: Path
    final: bool
    full_indices: bool
    monthly_projection: bool
    replay_reference: bool


def verify_reference(reference: Path, configuration: dict, state: ClimateState, plan: AnalogPlan,
                     latitude: np.ndarray, longitude: np.ndarray) -> bool:
    name = "v4" if configuration["target"] == TEST_SCENARIO else "joint"
    if configuration["release"] != RELEASE or configuration["comparison"][name] != V4_METHODS:
        raise ValueError("Expected the ClimX release and V4 weather calibration")
    np.testing.assert_array_equal(configuration["latitude_indices"], latitude)
    np.testing.assert_array_equal(configuration["longitude_indices"], longitude)
    updated = {file for file, digest in configuration["sources"].items()
               if hashlib.sha256((WORK / file).read_bytes()).hexdigest() != digest}
    replay = configuration["resolution"] == "lite" and updated == {"improvement-v4/run_v4.py"}
    if updated and not replay:
        raise ValueError(f"V4 source fingerprints changed: {sorted(updated)}")
    with np.load(reference / "emulator_parameters.npz") as saved:
        np.testing.assert_array_equal(saved["forecast_gmst_kelvin"], state.projected)
        np.testing.assert_array_equal(saved["donor_states"], plan.states)
        np.testing.assert_array_equal(saved["assignments"], plan.assignments)
        if tuple(zip(saved["donor_sources"], saved["donor_years"], strict=True)) != plan.entries:
            raise ValueError("The comparison used different donor scenarios or years")
        for field, correction in state.corrections.items():
            np.testing.assert_array_equal(saved[field], correction)
    return replay


def verify_rain_thresholds(before: np.ndarray, after: np.ndarray, thresholds: dict) -> set[str]:
    # The official spell and wet-day functions compare these exact daily amounts.
    for first in range(0, before.shape[1], 730):
        part = slice(first, first + 730)
        old = before[:, part] * indices_xclim.KG_M2_S_TO_MM_DAY
        new = after[:, part] * indices_xclim.KG_M2_S_TO_MM_DAY
        for boundary in thresholds:
            np.testing.assert_array_equal(old >= boundary, new >= boundary,
                                          err_msg=f"Rain adjustment crossed the fixed {boundary:g} mm threshold")
    return {name for indices in thresholds.values() for name in indices}


def run_tile(job: WeatherExperiment) -> dict:
    tile = job.tile
    started = time.perf_counter()
    stem = f"tile-{tile.first_row:03d}"
    paths = {test.name: tile.output / f"{stem}-{test.name}.nc" for test in job.variants}
    pending = tuple(test for test in job.variants if not paths[test.name].is_file())
    if not pending:
        return {"row": tile.first_row, "seconds": 0.}
    indices_xclim._PERCENTILE_CACHE.clear()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    projection = months if job.monthly_projection else None
    strategy = tile.options[0]
    plan = tile.plans[strategy.name]
    model = train_tile(tile.root, tile.training, tile.state, plan, strategy, tile.latitude_slots, tile.longitude_slots,
                       ancillary_training=tile.ancillary_training, include_ancillary=job.final)
    changed = set().union(*(test.fields for test in pending))
    use_all_fields = job.final or job.full_indices or job.replay_reference
    v4_methods = {field: method for field, method in V4_METHODS.items() if field in changed or use_all_fields}
    v4_job = WeatherTile(tile, {"v4": v4_methods}, job.final, monthly_projection=job.monthly_projection)
    v4_offsets = estimate_corrections(v4_job, model, layout, months)
    batches = range(0, strategy.members, tile.batch)

    def v4_weather(start: int, fields: set[str], ancillary: bool = False) -> dict[str, np.ndarray]:
        required = fields | {"tas"} if fields & {"tasmin", "tasmax"} else fields
        names = tuple(name for name in SCORED_DAILY_VARIABLES if name in required)
        values = weather_batch(tile, model, layout, start, names, ancillary=ancillary, monthly=projection)
        for field in required & v4_methods.keys():
            method = v4_methods[field]
            values[field] = correct_days(values[field], v4_offsets[field, method], field, months, values.get("tas"))
        return values

    observed = {}
    for start in batches:
        values = v4_weather(start, changed)
        for field in sorted(changed):
            moment = summarize_field(field, values[field], months.starts)
            if field in observed:
                observed[field] += moment
            else:
                observed[field] = moment
    del values
    requested = {option for test in pending for option in test.options}
    offsets = fit_weather_changes(tile.root, tile.training, tile.state, months, observed, strategy.members,
                                  tile.latitude_slots, tile.longitude_slots, requested)
    prepared = time.perf_counter() - started
    history = history_for(tile)
    coords = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    totals = {}
    replay = Comparison("reference-replay", ())
    for start in batches:
        fields = set(SCORED_DAILY_VARIABLES) if use_all_fields else changed
        baseline = v4_weather(start, fields, ancillary=job.final)
        for test in (*pending, replay) if job.replay_reference else pending:
            all_columns = job.full_indices or test is replay
            fields = set(SCORED_DAILY_VARIABLES) if all_columns else test.fields
            weather = {name: baseline[name] for name in fields}
            if "pr" in test.fields:
                occurrence = next((option for option in test.options if option in ("wet-frequency", "persistence")), None)
                amount = next((option for option in test.options if option in ("wet-intensity", "storm-excess")), None)
                weather["pr"] = apply_rain(baseline["pr"], months, offsets.get(occurrence), offsets.get(amount))
            for option in test.options:
                field = FIELDS_FOR[option]
                if field != "pr":
                    weather[field] = apply_temperature(
                        baseline[field], baseline["tas"], months, offsets[option], field == "tasmin",
                    )
            if job.final and (not all(np.isfinite(value).all() for value in weather.values()) or
                              ("pr" in weather and np.any(weather["pr"] < 0.))):
                raise ValueError(f"Invalid V5 weather at latitude row {tile.first_row}")
            columns = CLIMX_INDEX_COLUMNS if all_columns else test.columns
            if job.final and not all_columns and test.anchored_rain_indices:
                anchored = verify_rain_thresholds(baseline["pr"], weather["pr"], test.anchored_rain_indices)
                columns = tuple(name for name in columns if name not in anchored)
            daily = xr.Dataset({field: (DIMENSIONS, value) for field, value in weather.items()}, coords=coords)
            indices = equivalent_annual_indices(daily, history, group_years=tile.index_years, columns=columns)
            subtotal = indices.fillna(0).astype(np.float64).sum(dim="realization")
            totals[test.name] = subtotal if start == 0 else totals[test.name] + subtotal
            del weather, daily, indices
        del baseline
    if job.replay_reference:
        restored = (totals.pop(replay.name) / strategy.members).astype(np.float32)
        with xr.open_dataset(job.reference / f"{stem}-joint.nc") as control:
            xr.testing.assert_equal(restored, control[list(CLIMX_INDEX_COLUMNS)])
    for name, total in totals.items():
        prediction = (total / strategy.members).astype(np.float32)
        if job.final and not job.full_indices:
            prediction = complete_tile(prediction, job.reference / f"{stem}-v4.nc")
        write_indices(prediction, paths[name])
    return {"row": tile.first_row, "seconds": time.perf_counter() - started, "weather_fit_seconds": prepared}


def score_comparisons(args: argparse.Namespace, tiles: int, latitude: np.ndarray, longitude: np.ndarray,
                      native: bool, target: str, variants: tuple[Comparison, ...]) -> dict:
    control = files_to_dataset(args.reference, "joint", tiles)
    if native:
        truth = files_to_dataset(args.truth or WORK / "improvement-v4" / f"native-{target}", "truth", tiles)
        regions, _ = rnNSE._decode_mask()
        sample = regions[latitude[:, None], longitude]
        coverage = {"sample_land_cells": int(np.count_nonzero(sample >= 0)),
                    "sample_land_regions": int(len(np.unique(sample[sample >= 0])))}
    else:
        path = WORK / "improvement/lite-validation-16" / f"{target}_lite_truth_indices.nc"
        with xr.open_dataset(path) as source:
            truth = source[list(CLIMX_INDEX_COLUMNS)].load().fillna(0)
        coverage = {}
    results = {}
    for reference in (Comparison("v4", ()), *variants):
        prediction = control
        if reference.options:
            weather_indices = files_to_dataset(args.out, reference.name, tiles)
            if tuple(weather_indices.data_vars) != CLIMX_INDEX_COLUMNS:
                prediction = xr.merge(
                    [control.drop_vars(reference.columns), weather_indices], join="exact",
                )[list(CLIMX_INDEX_COLUMNS)]
            else:
                prediction = weather_indices
        scores = sampled_score(truth, prediction, latitude, longitude) if native else score_indices(truth, prediction)
        summary = skill_summary(scores)
        results[reference.name] = {"indices": scores, "summary": summary}
        logging.info("%s %s %s", target, reference.name, summary)
    coverage["scores"] = results
    return coverage


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--index-years", type=int, default=20)
    parser.add_argument("--full-indices", action="store_true")
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument("--smoke", action="store_true")
    sample.add_argument("--rows", nargs="+", type=int)
    args = parser.parse_args()
    if min(args.workers, args.index_years) < 1:
        parser.error("Expected positive worker and index partition counts")
    for name in args.variants:
        options = name.split("+")
        if (set(options) - set(CALIBRATIONS) or len(set(options)) != len(options) or
                {"wet-frequency", "persistence"} <= set(options) or {"wet-intensity", "storm-excess"} <= set(options)):
            parser.error(f"Invalid combination of daily weather adjustments: {name}")
    if len(set(args.variants)) != len(args.variants):
        parser.error("Repeated variant name")
    return args


def main() -> None:
    started = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = arguments()
    reference_path = args.reference / "configuration.json"
    reference = json.loads(reference_path.read_text())
    target, resolution = reference["target"], reference["resolution"]
    native, final = resolution == "native", target == TEST_SCENARIO
    training = tuple(reference["train"])
    forcings = tuple(reference["forcing_only_training"])
    if target not in (*TRAIN_SCENARIOS, TEST_SCENARIO) or target in {*training, *forcings}:
        raise ValueError("Keep the complete target scenario out of training")
    root = NATIVE_STAGE if native else LITE_STAGE
    latitude, longitude, latitude_slots, longitude_slots = grid(root, training[0], native, not final)
    state = learn_gmst(training, target, native=root, lite=LITE, lite_forcing_training=forcings)
    auxiliary = ancillary_sources(root, training)
    if list(auxiliary) != reference["ancillary_training"]:
        raise ValueError("V4 ancillary training inputs differ")
    strategy = replace(STRATEGIES["gated64"], members=reference["members"])
    plan = plan_members(state, training, strategy)
    replay_reference = verify_reference(args.reference, reference, state, plan, latitude_slots, longitude_slots)
    if native:
        write_native_reference(official_file(NATIVE, HISTORICAL_SUFFIX), DEFAULT_CACHE, 12)
    if args.smoke:
        latitude, longitude = latitude[:2], longitude[:4]
        latitude_slots, longitude_slots = latitude_slots[:2], longitude_slots[:4]
    size = reference["tile_size"]
    first_rows = list(range(0, len(latitude), size))
    if args.rows:
        if len(set(args.rows)) != len(args.rows) or set(args.rows) - set(first_rows):
            raise ValueError("Requested rows are not unique V4 tile starts")
        first_rows = sorted(args.rows)
    variants = tuple(Comparison("v5" if final else name, tuple(name.split("+"))) for name in args.variants)
    if final and (not native or len(variants) != 1 or (args.smoke and not args.full_indices)):
        raise ValueError("The native forecast must use one variant and smoke tests must compute all indices")
    args.out.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), *[Path(__file__).with_name(name) for name in
                             ("calibrate_v5.py", "weather_moments.py", "prepare_v5.py")]]
    configuration = {
        "release": RELEASE, "target": target, "resolution": resolution,
        "train": list(training), "forcing_only_training": list(forcings), "ancillary_training": list(auxiliary),
        "tile_size": size, "members": strategy.members, "batch": reference["batch"],
        "index_years": args.index_years, "comparison": {variant.name: list(variant.options) for variant in variants},
        "baseline_calibration": V4_METHODS, "latitude_indices": latitude_slots.tolist(),
        "longitude_indices": longitude_slots.tolist(), "full_indices": args.full_indices,
        "smoke": args.smoke, "tile_rows": first_rows, "monthly_projection": reference.get("monthly_projection", False),
        "reference_configuration_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "reference_replayed": replay_reference and not args.smoke,
        "reference_sources": reference["sources"],
        "sources": {str(path.resolve().relative_to(WORK)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    }
    manifest = args.out / "configuration.json"
    if manifest.exists() and json.loads(manifest.read_text()) != configuration:
        raise ValueError("Existing tiles were generated with different model settings")
    write_json(manifest, configuration)
    jobs = []
    for first in first_rows:
        rows = slice(first, first + size)
        tile = WorkTile(root, args.out, latitude_slots[rows], longitude_slots, latitude[rows], longitude,
                        target, training, auxiliary, (strategy,), state, {strategy.name: plan}, first,
                        reference["batch"], native, not final, args.index_years)
        jobs.append(WeatherExperiment(tile, variants, args.reference.resolve(), final, args.full_indices,
                                      configuration["monthly_projection"], configuration["reference_replayed"]))
    logging.info("%s %s started with %d tiles, %s", resolution, target, len(jobs), args.variants)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        active = [pool.submit(run_tile, job) for job in jobs]
        for count, item in enumerate(as_completed(active), 1):
            report = item.result()
            logging.info("%s %d/%d tiles in %.1fs %s", target, count, len(jobs), time.perf_counter() - started, report)
    if args.smoke or args.rows:
        return
    if final:
        prediction = files_to_dataset(args.out, "v5", len(jobs))
        if dict(prediction.sizes) != {"time": 86, "lat": 192, "lon": 288}:
            raise ValueError(f"Unexpected main-track grid {prediction.sizes}")
        np.testing.assert_allclose(prediction.lat, LAT, atol=1e-5, rtol=0)
        np.testing.assert_allclose(prediction.lon, LON, atol=1e-5, rtol=0)
        output = write_kaggle_submission_parquet(prediction, args.out / BASENAME, compression="zstd")
        result = {"file": verify_parquet(output)}
    else:
        result = score_comparisons(args, len(jobs), latitude_slots, longitude_slots, native, target, variants)
    result.update(configuration=configuration, elapsed_seconds=time.perf_counter() - started)
    write_json(args.out / "run.json", result)


if __name__ == "__main__":
    main()
