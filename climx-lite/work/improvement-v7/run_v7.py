"""Run the seasonal spell and five-day precipitation emulator on the native grid."""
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

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "improvement-v6"))

from run_v6 import (
    CLIMX_INDEX_COLUMNS, DIMENSIONS, EVENTS, INDICES_BY_FIELD, JOINT as V6, LAT, LITE, LON, NATIVE_STAGE,
    RELEASE, SCORED_DAILY_VARIABLES, STRATEGIES, TEST_SCENARIO, V4_METHODS, V5_OPTIONS, Months,
    WeatherTile, WorkTile, adjust_events, apply_rain, apply_temperature, calendar_layout, correct_days,
    count_events, equivalent_annual_indices, estimate_corrections, files_to_dataset, fit_event_adjustments,
    fit_weather_changes, grid, history_for, indices_xclim, learn_gmst, plan_members, projected_calendar,
    sampled_score, skill_summary, summarize_field, train_tile, verify_parquet, weather_batch, write_indices,
    write_json, write_kaggle_submission_parquet,
)
from index_cache import complete_tile
from calibrate_spells import adjust, fit_adjustment, fit_targets
from prepare_v7 import CACHE
from rain_spells import seasons, summarize


RAIN = tuple(INDICES_BY_FIELD["pr"])
TEMPERATURE = tuple(name for name in SCORED_DAILY_VARIABLES if name != "pr")
BASENAME = "submission_climx_native_v7.parquet"
OPTIONS = {"v7": (1., 1.), "v7-soft": (.50, .65), "v7-spells": (1., 0.), "v7-storms": (0., 1.)}


@dataclass(frozen=True)
class Job:
    core: WorkTile
    reference: Path
    variants: tuple[str, ...]
    daily_projection: bool
    full_weather: bool
    replay: bool


def native_reference(reference: Path) -> dict:
    config = json.loads((reference / "configuration.json").read_text())
    if (config["release"] != RELEASE or config["resolution"] != "native" or config["smoke"]
            or config["baseline_calibration"] != V4_METHODS or config["v5_methods"] != list(V5_OPTIONS)
            or config["v6_events"] != EVENTS or V6 not in config["variants"]):
        raise ValueError("Expected the validated native V6 weather model")
    for file, expected in config["sources"].items():
        if hashlib.sha256((WORK / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"V6 input source changed: {file}")
    return config


def baseline(job: Job, layout: tuple[np.ndarray, ...], months: Months):
    tile = job.core
    strategy = tile.options[0]
    projection = None if job.daily_projection else months
    model = train_tile(tile.root, tile.training, tile.state, tile.plans[strategy.name], strategy,
                       tile.latitude_slots, tile.longitude_slots, ancillary_training=tile.ancillary_training,
                       include_ancillary=job.full_weather)
    v4_methods = V4_METHODS if job.full_weather else {"pr": V4_METHODS["pr"]}
    v4_job = WeatherTile(tile, {"v4": v4_methods}, job.full_weather, monthly_projection=projection is not None)
    v4_offsets = estimate_corrections(v4_job, model, layout, months)

    def v4(first: int, fields: tuple[str, ...], all_fields: bool = False) -> dict:
        values = weather_batch(tile, model, layout, first, fields, ancillary=all_fields, monthly=projection)
        for field, method in v4_methods.items():
            if field in values:
                values[field] = correct_days(values[field], v4_offsets[field, method], field, months, values.get("tas"))
        return values

    methods = V5_OPTIONS if job.full_weather else ("storm-excess",)
    fields = SCORED_DAILY_VARIABLES if job.full_weather else ("pr",)
    moments = {}
    for first in range(0, strategy.members, tile.batch):
        values = v4(first, fields)
        for field in (*EVENTS, "pr") if job.full_weather else ("pr",):
            moment = summarize_field(field, values[field], months.starts)
            if field in moments:
                moments[field] += moment
            else:
                moments[field] = moment
    offsets = fit_weather_changes(tile.root, tile.training, tile.state, months, moments, strategy.members,
                                  tile.latitude_slots, tile.longitude_slots, set(methods))

    def v5(first: int, names: tuple[str, ...], all_fields: bool = False) -> dict:
        values = v4(first, names, all_fields)
        if "pr" in values:
            values["pr"] = apply_rain(values["pr"], months, None, offsets["storm-excess"])
        if "tasmin" in values:
            values["tasmin"] = apply_temperature(values["tasmin"], values["tas"], months, offsets["cold-tail"], True)
            values["tasmax"] = apply_temperature(values["tasmax"], values["tas"], months, offsets["warm-tail"], False)
        return values

    events = {}
    if job.full_weather:
        for first in range(0, strategy.members, tile.batch):
            values = v5(first, TEMPERATURE)
            for name in EVENTS:
                count = count_events(values[name], months.starts, name).sum(axis=0, dtype=np.uint16)
                if name in events:
                    events[name] += count
                else:
                    events[name] = count
        events = fit_event_adjustments(tile, events, strategy.members)

    def weather(first: int, only_rain: bool = False) -> dict:
        if only_rain or not job.full_weather:
            return v5(first, ("pr",))
        return adjust_events(v5(first, SCORED_DAILY_VARIABLES, all_fields=True), months, events)

    return weather


def run_tile(job: Job) -> dict:
    tile = job.core
    started = time.monotonic()
    stem = f"tile-{tile.first_row:03d}"
    parameters = tile.output / f"{stem}-rain-parameters.npz"
    marker = tile.output / f"{stem}-verification.json"
    destinations = {name: tile.output / f"{stem}-{name}.nc" for name in job.variants}
    pending = tuple(name for name, path in destinations.items() if not path.is_file())
    if not pending and marker.is_file() and parameters.is_file():
        return json.loads(marker.read_text())
    indices_xclim._PERCENTILE_CACHE.clear()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    slots = layout[0] * 4 + seasons(layout[2])
    weather = baseline(job, layout, months)
    members = tile.options[0].members
    batches = range(0, members, tile.batch)
    summary = None
    for first in batches:
        sample = summarize(weather(first, only_rain=True)["pr"], slots, 86 * 4)
        if summary is None:
            summary = sample
        else:
            summary += sample
    adjustment = fit_adjustment(fit_targets(tile), summary, members)
    if not all(np.isfinite(value).all() for value in vars(adjustment).values()):
        raise ValueError("Invalid regional-seasonal rain parameters")
    del summary
    fitting = time.monotonic() - started

    history = history_for(tile)
    coords = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    totals = {}
    columns = CLIMX_INDEX_COLUMNS if job.full_weather else RAIN
    for first in batches:
        daily_fields = weather(first)
        rain = daily_fields["pr"]
        for name in (*pending, V6) if job.replay else pending:
            changed = dict(daily_fields)
            if name != V6:
                changed["pr"] = adjust(rain, slots, adjustment, *OPTIONS[name])
            if np.any(changed["pr"] < 0.) or not np.isfinite(changed["pr"]).all():
                raise ValueError("Non-finite or negative daily precipitation")
            daily = xr.Dataset({field: (DIMENSIONS, values) for field, values in changed.items()}, coords=coords)
            indices = equivalent_annual_indices(daily, history, group_years=tile.index_years, columns=columns)
            value = indices.fillna(0).astype(np.float64).sum(dim="realization")
            totals[name] = value if first == 0 else totals[name] + value
            del daily, indices, changed
        del daily_fields, rain
    reference = job.reference / f"{stem}-{V6}.nc"
    if job.replay:
        with xr.open_dataset(reference) as original:
            checked = (totals.pop(V6) / members).astype(np.float32)
            xr.testing.assert_equal(original[list(columns)], checked[list(columns)])
    for name, total in totals.items():
        indices = (total / members).astype(np.float32)
        if not job.full_weather:
            indices = complete_tile(indices, reference)
        write_indices(indices, destinations[name])
    temporary = parameters.with_suffix(".part.npz")
    np.savez_compressed(temporary, **vars(adjustment))
    temporary.replace(parameters)
    result = {"row": tile.first_row, "exact_v6_replay": job.replay,
              "fit_seconds": fitting, "seconds": time.monotonic() - started}
    write_json(marker, result)
    return result


def jobs_for(args, config: dict) -> tuple[list[Job], dict]:
    target = config["target"]
    training = tuple(config["train"])
    forcing = tuple(config["forcing_only_training"])
    auxiliary = tuple(config["ancillary_training"])
    if not training or target in (*training, *forcing) or auxiliary != training:
        raise ValueError("Invalid native training split")
    latitude, longitude, row, col = grid(NATIVE_STAGE, training[0], True, target != TEST_SCENARIO)
    np.testing.assert_array_equal(row, config["latitude_indices"])
    np.testing.assert_array_equal(col, config["longitude_indices"])
    state = learn_gmst(training, target, native=NATIVE_STAGE, lite=LITE, lite_forcing_training=forcing)
    state = replace(state, holdout_observed=None)
    strategy = replace(STRATEGIES["gated64"], members=config["members"])
    plan = plan_members(state, training, strategy)
    with np.load(args.reference / "emulator_parameters.npz") as original:
        for name, values in dict(forecast_gmst_kelvin=state.projected, assignments=plan.assignments,
                                 donor_states=plan.states, **state.corrections).items():
            np.testing.assert_array_equal(original[name], values)
        if tuple(zip(original["donor_sources"], original["donor_years"], strict=True)) != plan.entries:
            raise ValueError("V6 and V7 used different weather members")

    size = config["tile_size"]
    rows = args.rows or list(range(0, len(row), size))
    if len(set(rows)) != len(rows) or not set(rows) <= set(config["tile_rows"]):
        raise ValueError("Unknown or overlapping latitude tiles")
    jobs = []
    for first in rows:
        piece = slice(first, first + size)
        tile = WorkTile(NATIVE_STAGE, args.out, row[piece], col, latitude[piece], longitude, target, training,
                        auxiliary, (strategy,), state, {strategy.name: plan}, first, config["batch"],
                        True, target != TEST_SCENARIO, args.index_years)
        replay = first in args.replay_rows
        jobs.append(Job(tile, args.reference.resolve(), tuple(args.variants), config["daily_projection"],
                        args.full_weather, replay))
    files = ("run_v7.py", "calibrate_spells.py", "prepare_v7.py", "rain_spells.py")
    model = {**config, "tile_rows": rows, "variants": args.variants, "index_years": args.index_years,
             "full_daily_replay": args.full_weather, "replay_rows": args.replay_rows,
             "new_sources": {file: hashlib.sha256((HERE / file).read_bytes()).hexdigest() for file in files},
             "reference_sha256": hashlib.sha256((args.reference / "configuration.json").read_bytes()).hexdigest(),
             "rain_training": {case: json.loads((CACHE / case / "configuration.json").read_text()) for case in training},
             "rain_adjustments": {name: list(OPTIONS[name]) for name in args.variants}}
    return jobs, model


def evaluate(args, config: dict) -> dict:
    count = len(config["tile_rows"])
    target = config["target"]
    truth = files_to_dataset(WORK / "improvement-v4" / f"native-{target}", "truth", count)
    row, col = map(np.array, (config["latitude_indices"], config["longitude_indices"]))
    scores = {}
    old = files_to_dataset(args.reference, V6, count)
    scores[V6] = sampled_score(truth, old, row, col)
    for name in args.variants:
        projected = files_to_dataset(args.out, name, count)
        xr.testing.assert_equal(old.drop_vars(list(RAIN)), projected.drop_vars(list(RAIN)))
        scores[name] = sampled_score(truth, projected, row, col)
        logging.info("%s %s %s", target, name, skill_summary(scores[name]))
    return {"scores": scores}


def forecast(args, config: dict) -> dict:
    name, = args.variants
    data = files_to_dataset(args.out, name, len(config["tile_rows"]))
    if dict(data.sizes) != {"time": 86, "lat": len(LAT), "lon": len(LON)}:
        raise ValueError(f"Unexpected forecast shape {data.sizes}")
    np.testing.assert_allclose(data.lat, LAT, rtol=0., atol=1e-5)
    np.testing.assert_allclose(data.lon, LON, rtol=0., atol=1e-5)
    parquet = write_kaggle_submission_parquet(data, args.out / BASENAME, compression="zstd")
    return {"file": verify_parquet(parquet)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", choices=OPTIONS, nargs="+", default=["v7"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--index-years", type=int, default=20)
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--replay-rows", nargs="*", type=int, default=[])
    parser.add_argument("--full-weather", action="store_true")
    parser.add_argument("--fresh-workers", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.index_years < 1 or len(set(args.variants)) != len(args.variants):
        parser.error("Expected positive counts and unique model variants")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    started = time.monotonic()
    config = native_reference(args.reference)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, model = jobs_for(args, config)
    manifest = args.out / "configuration.json"
    if manifest.exists() and json.loads(manifest.read_text()) != model:
        raise ValueError("Saved V7 predictions use a different configuration")
    write_json(manifest, model)
    group_size = args.workers if args.fresh_workers else len(jobs)
    completed = 0
    for first in range(0, len(jobs), group_size):
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            tasks = [pool.submit(run_tile, job) for job in jobs[first:first + group_size]]
            for result in as_completed(tasks):
                completed += 1
                logging.info("%s %d/%d tiles after %.1fs %s", config["target"], completed, len(jobs),
                             time.monotonic() - started, result.result())
    if args.rows:
        return
    record = forecast(args, model) if config["target"] == TEST_SCENARIO else evaluate(args, model)
    record.update(configuration=model, elapsed_seconds=time.monotonic() - started)
    write_json(args.out / "run.json", record)


if __name__ == "__main__":
    main()
