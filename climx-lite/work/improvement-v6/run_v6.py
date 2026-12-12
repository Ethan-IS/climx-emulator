"""Train and evaluate the ClimX daily emulator with native SSP5-8.5 weather."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
import hashlib
import json
import logging
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import xarray as xr

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "improvement-v5"))
sys.path.insert(0, str(WORK / "improvement-next"))

from run_v5 import (
    CLIMX_INDEX_COLUMNS, DEFAULT_CACHE, HISTORICAL_SUFFIX, INDICES_BY_FIELD, LAT, LITE, LON, NATIVE,
    NATIVE_STAGE, RELEASE, SCORED_DAILY_VARIABLES, STRATEGIES, TEST_SCENARIO, TRAIN_SCENARIOS, V4_METHODS,
    WeatherTile, WorkTile, ancillary_sources, calendar_layout, correct_days, estimate_corrections, files_to_dataset,
    grid, history_for, indices_xclim, learn_gmst, official_file, plan_members, projected_calendar, sampled_score,
    skill_summary, train_tile, verify_parquet, weather_batch, write_indices, write_json, write_kaggle_submission_parquet,
    write_native_reference,
)
from annual_partitions import equivalent_annual_indices
from calibrate_daily import Months
from calibrate_v5 import apply_rain, apply_temperature, fit_weather_changes
from future_runner import DIMENSIONS
from temperature_events import EVENTS, adjust_events, count_events, fit_event_adjustments
from weather_moments import summarize_field


HERE = Path(__file__).resolve().parent
ADDED_SCENARIO = "ssp585"
V5_OPTIONS = ("storm-excess", "cold-tail", "warm-tail")
THERMAL_FIELDS = tuple(name for name in SCORED_DAILY_VARIABLES if name != "pr")
EVENT_COLUMNS = tuple(index for index in CLIMX_INDEX_COLUMNS
                      if any(index in INDICES_BY_FIELD[field] for field in EVENTS))
CONTROL = "weather-only"
JOINT = "v6"
BASENAME = "submission_climx_native_v6.parquet"


@dataclass(frozen=True)
class Tile:
    core: WorkTile
    variants: tuple[str, ...]
    full_indices: bool
    daily_projection: bool


def run_tile(job: Tile) -> dict:
    tile = job.core
    started = time.perf_counter()
    stem = f"tile-{tile.first_row:03d}"
    paths = {name: tile.output / f"{stem}-{name}.nc" for name in job.variants}
    if all(path.is_file() for path in paths.values()):
        return {"row": tile.first_row, "seconds": 0.}
    indices_xclim._PERCENTILE_CACHE.clear()
    forecast_time = projected_calendar()
    layout = calendar_layout(forecast_time)
    months = Months.from_calendar(layout[0], layout[2])
    monthly = None if job.daily_projection else months
    strategy = tile.options[0]
    ancillary = tile.target == TEST_SCENARIO
    model = train_tile(tile.root, tile.training, tile.state, tile.plans[strategy.name], strategy,
                       tile.latitude_slots, tile.longitude_slots, ancillary_training=tile.ancillary_training,
                       include_ancillary=ancillary)
    original = WeatherTile(tile, {"v4": V4_METHODS}, ancillary, monthly_projection=monthly is not None)
    v4_offsets = estimate_corrections(original, model, layout, months)
    batches = range(0, strategy.members, tile.batch)

    def weather_v4(first: int, fields: tuple[str, ...], all_fields: bool = False) -> dict[str, np.ndarray]:
        weather = weather_batch(tile, model, layout, first, fields, ancillary=all_fields, monthly=monthly)
        for field, method in V4_METHODS.items():
            if field in weather:
                weather[field] = correct_days(weather[field], v4_offsets[field, method], field, months, weather["tas"])
        return weather

    moments = {}
    for first in batches:
        weather = weather_v4(first, SCORED_DAILY_VARIABLES)
        for field in (*EVENTS, "pr"):
            current = summarize_field(field, weather[field], months.starts)
            if field in moments:
                moments[field] += current
            else:
                moments[field] = current
    v5_offsets = fit_weather_changes(tile.root, tile.training, tile.state, months, moments, strategy.members,
                                     tile.latitude_slots, tile.longitude_slots, set(V5_OPTIONS))
    del moments, weather

    def weather_v5(first: int, fields: tuple[str, ...], all_fields: bool = False) -> dict[str, np.ndarray]:
        weather = weather_v4(first, fields, all_fields)
        if "pr" in weather:
            weather["pr"] = apply_rain(weather["pr"], months, None, v5_offsets["storm-excess"])
        weather["tasmin"] = apply_temperature(weather["tasmin"], weather["tas"], months, v5_offsets["cold-tail"], True)
        weather["tasmax"] = apply_temperature(weather["tasmax"], weather["tas"], months, v5_offsets["warm-tail"], False)
        return weather

    event_counts = {}
    for first in batches:
        weather = weather_v5(first, THERMAL_FIELDS)
        for field in EVENTS:
            current = count_events(weather[field], months.starts, field).sum(axis=0, dtype=np.uint16)
            if field in event_counts:
                event_counts[field] += current
            else:
                event_counts[field] = current
    events = fit_event_adjustments(tile, event_counts, strategy.members)
    if any(not np.isfinite(shift).all() for shift in events.values()):
        raise ValueError(f"Invalid temperature event adjustment at latitude row {tile.first_row}")
    del event_counts, weather
    fit_seconds = time.perf_counter() - started

    history = history_for(tile)
    coords = {"time": forecast_time.values, "lat": tile.latitude, "lon": tile.longitude}
    totals = {}
    for first in batches:
        baseline = weather_v5(first, SCORED_DAILY_VARIABLES, all_fields=ancillary)
        if ancillary and (not all(np.isfinite(values).all() for values in baseline.values()) or
                          np.any(baseline["pr"] < 0.)):
            raise ValueError(f"Invalid native weather at latitude row {tile.first_row}")
        for name in job.variants:
            weather = adjust_events(baseline, months, events) if name == JOINT else baseline
            full = name == CONTROL or job.full_indices
            requested = CLIMX_INDEX_COLUMNS if full else EVENT_COLUMNS
            fields = weather if full else {field: weather[field] for field in EVENTS}
            data = xr.Dataset({field: (DIMENSIONS, array) for field, array in fields.items()}, coords=coords)
            indices = equivalent_annual_indices(data, history, group_years=tile.index_years, columns=requested)
            subtotal = indices.fillna(0).astype(np.float64).sum(dim="realization")
            totals[name] = subtotal if first == 0 else totals[name] + subtotal
            del data, indices, weather, fields
        del baseline

    complete = {name: (values / strategy.members).astype(np.float32) for name, values in totals.items()}
    if not job.full_indices:
        # The two forecasts have identical daily tas and pr for every realization.
        # Their official indices therefore need a single calculation per batch.
        unchanged = complete[CONTROL].drop_vars(list(EVENT_COLUMNS))
        complete[JOINT] = xr.merge([unchanged, complete[JOINT]], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    for name, values in complete.items():
        write_indices(values, paths[name])
    return {"row": tile.first_row, "fit_seconds": fit_seconds, "seconds": time.perf_counter() - started}


def arguments() -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--truth", type=Path)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--index-years", type=int)
    cli.add_argument("--retain-reference-weather", action="store_true")
    cli.add_argument("--full-indices", action="store_true")
    cli.add_argument("--daily-projection", action="store_true")
    subset = cli.add_mutually_exclusive_group()
    subset.add_argument("--rows", type=int, nargs="+")
    subset.add_argument("--sample", action="store_true")
    args = cli.parse_args()
    if args.workers < 1 or (args.index_years is not None and args.index_years < 1):
        cli.error("Expected positive worker and index partition counts")
    return args


def score_run(args: argparse.Namespace, target: str, tiles: int, latitude_slots: np.ndarray,
              longitude_slots: np.ndarray, variants: tuple[str, ...]) -> dict:
    root = args.truth or WORK / "improvement-v4" / f"native-{target}"
    truth = files_to_dataset(root, "truth", tiles)
    scores = {}
    for name in variants:
        predicted = files_to_dataset(args.out, name, tiles)
        values = sampled_score(truth, predicted, latitude_slots, longitude_slots)
        scores[name] = {"indices": values, "summary": skill_summary(values)}
        logging.info("%s %s %s", target, name, scores[name]["summary"])
    return {"scores": scores}


def write_checked_projection(output: Path, tiles: int) -> dict:
    prediction = files_to_dataset(output, JOINT, tiles)
    if dict(prediction.sizes) != {"time": 86, "lat": 192, "lon": 288}:
        raise ValueError(f"Unexpected full-resolution forecast grid {prediction.sizes}")
    np.testing.assert_allclose(prediction.lat, LAT, atol=1e-5, rtol=0.)
    np.testing.assert_allclose(prediction.lon, LON, atol=1e-5, rtol=0.)
    submission = write_kaggle_submission_parquet(prediction, output / BASENAME, compression="zstd")
    return verify_parquet(submission)


def main() -> None:
    started = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = arguments()
    path = args.reference / "configuration.json"
    reference = json.loads(path.read_text())
    target = reference["target"]
    if reference["release"] != RELEASE or reference["resolution"] != "native":
        raise ValueError("Expected a native reference on the pinned ClimX release")
    if reference["baseline_calibration"] != V4_METHODS or list(reference["comparison"].values()) != [list(V5_OPTIONS)]:
        raise ValueError("The V6 comparison expects the validated V5 calibrations")
    final = target == TEST_SCENARIO
    training = tuple(reference["train"])
    forcings = tuple(reference["forcing_only_training"])
    if not args.retain_reference_weather:
        if target == ADDED_SCENARIO or ADDED_SCENARIO in training:
            raise ValueError("Keep SSP5-8.5 out of training when it is the withheld scenario")
        training = (*training, ADDED_SCENARIO)
        forcings = tuple(name for name in forcings if name != ADDED_SCENARIO)
    if target not in (*TRAIN_SCENARIOS, TEST_SCENARIO) or target in {*training, *forcings}:
        raise ValueError("The target scenario must be fully withheld")
    root = NATIVE_STAGE
    latitude, longitude, lat_slots, lon_slots = grid(root, training[0], True, not final)
    np.testing.assert_array_equal(lat_slots, reference["latitude_indices"])
    np.testing.assert_array_equal(lon_slots, reference["longitude_indices"])
    state = learn_gmst(training, target, native=root, lite=LITE, lite_forcing_training=forcings)
    state = replace(state, holdout_observed=None)
    strategy = replace(STRATEGIES["gated64"], members=reference["members"])
    donors = plan_members(state, training, strategy)
    auxiliary = ancillary_sources(root, training)
    if auxiliary != training:
        raise ValueError("Each native scenario must supply all seven daily fields")
    write_native_reference(official_file(NATIVE, HISTORICAL_SUFFIX), DEFAULT_CACHE, 12)

    size = reference["tile_size"]
    if args.sample:
        latitude, longitude = latitude[:2], longitude[:4]
        lat_slots, lon_slots = lat_slots[:2], lon_slots[:4]
    first_rows = list(range(0, len(latitude), size))
    if args.rows:
        if len(set(args.rows)) != len(args.rows) or set(args.rows) - set(first_rows):
            raise ValueError("Expected unique latitude row starts on the V5 grid")
        first_rows = sorted(args.rows)
    year_group = args.index_years or reference["index_years"]
    variants = (JOINT,) if final else (CONTROL, JOINT)
    args.out.mkdir(parents=True, exist_ok=True)
    files = (HERE / "run_v6.py", WORK / "improvement-next/temperature_events.py",
             *(WORK / file for file in reference["sources"]), *(WORK / file for file in reference["reference_sources"]))
    config = {"release": RELEASE, "target": target, "resolution": "native",
              "train": list(training), "forcing_only_training": list(forcings), "ancillary_training": list(auxiliary),
              "tile_size": size, "batch": reference["batch"], "members": strategy.members, "index_years": year_group,
              "variants": list(variants), "full_indices": final or args.full_indices, "daily_projection": args.daily_projection,
              "v5_methods": list(V5_OPTIONS), "v6_events": EVENTS, "baseline_calibration": V4_METHODS,
              "latitude_indices": lat_slots.tolist(), "longitude_indices": lon_slots.tolist(),
              "tile_rows": first_rows, "smoke": args.sample,
              "reference_configuration_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "sources": {str(file.relative_to(WORK)): hashlib.sha256(file.read_bytes()).hexdigest() for file in files}}
    manifest = args.out / "configuration.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Existing tiles were computed with a different model configuration")
    write_json(manifest, config)
    np.savez_compressed(args.out / "emulator_parameters.npz", forecast_gmst_kelvin=state.projected,
                        donor_states=donors.states, assignments=donors.assignments,
                        donor_sources=[name for name, _ in donors.entries],
                        donor_years=[year for _, year in donors.entries], **state.corrections)
    jobs = []
    for first in first_rows:
        end = slice(first, first + size)
        core = WorkTile(root, args.out, lat_slots[end], lon_slots, latitude[end], longitude,
                        target, training, auxiliary, (strategy,), state, {strategy.name: donors}, first,
                        reference["batch"], True, not final, year_group)
        jobs.append(Tile(core, variants, config["full_indices"], args.daily_projection))
    logging.info("%s started for %d tiles %s | trained on %s", target, len(jobs), variants, training)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        active = [pool.submit(run_tile, job) for job in jobs]
        for count, item in enumerate(as_completed(active), 1):
            logging.info("%s %d/%d in %.1fs %s", target, count, len(jobs), time.perf_counter() - started, item.result())
    if args.sample or args.rows:
        return
    record = ({"file": write_checked_projection(args.out, len(jobs))} if final else
              score_run(args, target, len(jobs), lat_slots, lon_slots, variants))
    record.update(configuration=config, elapsed_seconds=time.perf_counter() - started)
    write_json(args.out / "run.json", record)


if __name__ == "__main__":
    main()
