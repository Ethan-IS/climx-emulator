"""Test seasonal temperature centering on the fixed V5 holdout cases."""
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

from run_v5 import (
    CLIMX_INDEX_COLUMNS, DEFAULT_CACHE, HISTORICAL_SUFFIX, INDICES_BY_FIELD, LITE, LITE_STAGE, NATIVE,
    NATIVE_STAGE, STRATEGIES, TRAIN_SCENARIOS, V4_METHODS, WeatherTile, WorkTile, ancillary_sources,
    calendar_layout, correct_days, estimate_corrections, files_to_dataset, grid, history_for, indices_xclim,
    learn_gmst, official_file, plan_members, projected_calendar, sampled_score, score_indices, skill_summary,
    train_tile, verify_reference, weather_batch, write_indices, write_json, write_native_reference,
)
from annual_partitions import equivalent_annual_indices
from calibrate_daily import Months, climate_fit
from calibrate_v5 import apply_temperature, continuous_response, fit_weather_changes
from future_model import monthly_tile
from future_runner import DIMENSIONS
from temperature_events import EVENTS, adjust_events, count_events, fit_event_adjustments
from weather_moments import MEAN, VARIANCE, summarize_field


HERE = Path(__file__).resolve().parent
V5 = WORK / "improvement-v5"
V5_CHOICE = "storm-excess+cold-tail+warm-tail"
FIELDS = ("tas", "tasmin", "tasmax")
V5_TAILS = {"tasmin": "cold-tail", "tasmax": "warm-tail"}
THERMAL_INDICES = {name for field in V5_TAILS for name in INDICES_BY_FIELD[field]} | {"GSL"}
COLUMNS = tuple(name for name in CLIMX_INDEX_COLUMNS if name in THERMAL_INDICES)
CENTERS = ("shared-mean", "diurnal-center")
VARIANTS = (*CENTERS, "event-frequency", "night-center")
NIGHT_COLUMNS = INDICES_BY_FIELD["tasmin"]


@dataclass(frozen=True)
class Tile:
    weather: WorkTile
    reference: Path
    monthly_projection: bool
    variants: tuple[str, ...]


@dataclass(frozen=True)
class MonthBlend:
    lower: np.ndarray
    upper: np.ndarray
    fraction: np.ndarray

    @classmethod
    def create(cls, months: Months) -> MonthBlend:
        centers = months.starts + (months.day_counts - 1) / 2
        dates = np.arange(len(months.daily_slots))
        upper = np.searchsorted(centers, dates, side="right").clip(1, len(centers) - 1)
        lower = upper - 1
        fraction = ((dates - centers[lower]) / (centers[upper] - centers[lower])).clip(0., 1.)
        return cls(lower, upper, fraction.astype(np.float32))

    def apply(self, values: np.ndarray, dates: slice) -> np.ndarray:
        left = values[self.lower[dates]]
        right = values[self.upper[dates]]
        amount = self.fraction[dates, None, None]
        return left + amount * (right - left)


def add_moments(storage: dict[str, np.ndarray], weather: dict[str, np.ndarray], months: Months,
                fields: tuple[str, ...]) -> None:
    for field in fields:
        values = summarize_field(field, weather[field], months.starts)
        if field in storage:
            storage[field] += values
        else:
            storage[field] = values


def fit_centers(tile: WorkTile, observed: dict[str, np.ndarray], members: int) -> dict[str, np.ndarray]:
    fit = climate_fit(tile.state, tile.training)
    shape = (-1, 12, len(tile.latitude), len(tile.longitude))
    adjustments = {}
    for field in observed:
        training = monthly_tile(tile.root, tile.training, field, tile.latitude_slots, tile.longitude_slots,
                                tile.state.training_years)[..., 0]
        expected = continuous_response(training, fit, (-1.5, 6.), .55).reshape(observed[field].shape[:-1])
        predicted = observed[field][..., MEAN] / members
        # Estimate only the residual seasonal bias after fitting V5 to this training fold.
        deviation = (expected - predicted).reshape(shape)
        reliable = .75 + .25 * fit.support[:, None, None, None]
        adjustments[field] = (.78 * reliable * deviation).clip(-1.5, 1.5).reshape(predicted.shape)
    return adjustments


def center_body(values: np.ndarray, moments: tuple[np.ndarray, np.ndarray], months: Months, dates: slice,
                shift: np.ndarray, direction: float) -> np.ndarray:
    center, spread = moments
    slots = months.daily_slots[dates]
    tail = direction * (values - center[slots]) / spread[slots]
    body = np.clip((2.25 - tail) / 1.55, 0., 1.)
    return values + body * shift


def adjust_night(weather: dict[str, np.ndarray], center: np.ndarray, distribution: tuple[np.ndarray, np.ndarray],
                 months: Months, blend: MonthBlend) -> dict[str, np.ndarray]:
    night = np.empty_like(weather["tasmin"])
    for first in range(0, night.shape[1], 730):
        dates = slice(first, first + 730)
        night[:, dates] = center_body(weather["tasmin"][:, dates], distribution, months, dates,
                                     blend.apply(center, dates), -1.)
    np.minimum(night, weather["tas"], out=night)
    return {"tasmin": night}


def adjust_weather(weather: dict[str, np.ndarray], centers: dict[str, np.ndarray],
                   distribution: dict[str, tuple[np.ndarray, np.ndarray]], months: Months, blend: MonthBlend,
                   method: str) -> dict[str, np.ndarray]:
    corrected = {field: np.empty_like(weather[field]) for field in FIELDS}
    for first in range(0, weather["tas"].shape[1], 730):
        dates = slice(first, first + 730)
        shared = blend.apply(centers["tas"], dates)
        corrected["tas"][:, dates] = weather["tas"][:, dates] + shared
        for field, sign in (("tasmin", -1.), ("tasmax", 1.)):
            values = weather[field][:, dates]
            if method == "shared-mean":
                corrected[field][:, dates] = values + shared
                continue
            shift = blend.apply(centers[field], dates)
            corrected[field][:, dates] = center_body(values, distribution[field], months, dates, shift, sign)
    np.minimum(corrected["tasmin"], corrected["tas"], out=corrected["tasmin"])
    np.maximum(corrected["tasmax"], corrected["tas"], out=corrected["tasmax"])
    return corrected


def run_tile(job: Tile) -> dict:
    tile = job.weather
    started = time.perf_counter()
    stem = f"tile-{tile.first_row:03d}"
    paths = {name: tile.output / f"{stem}-{name}.nc" for name in job.variants}
    if all(path.is_file() for path in paths.values()):
        return {"row": tile.first_row, "seconds": 0.}
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    projection = months if job.monthly_projection else None
    strategy = tile.options[0]
    model = train_tile(tile.root, tile.training, tile.state, tile.plans[strategy.name], strategy,
                       tile.latitude_slots, tile.longitude_slots, ancillary_training=tile.ancillary_training,
                       include_ancillary=False)
    night_only = job.variants == ("v5-replay", "night-center")
    use_fields = ("tas", "tasmin") if night_only else FIELDS
    use_tails = {field: option for field, option in V5_TAILS.items() if field in use_fields}
    columns = tuple(name for name in CLIMX_INDEX_COLUMNS if name in NIGHT_COLUMNS) if night_only else COLUMNS
    methods = {field: V4_METHODS[field] for field in use_tails}
    v4 = WeatherTile(tile, {"v4": methods}, False, monthly_projection=job.monthly_projection)
    corrections = estimate_corrections(v4, model, layout, months)
    batches = range(0, strategy.members, tile.batch)

    def v4_weather(start: int) -> dict[str, np.ndarray]:
        fields = weather_batch(tile, model, layout, start, use_fields, ancillary=False, monthly=projection)
        for field, method in methods.items():
            fields[field] = correct_days(fields[field], corrections[field, method], field, months, fields["tas"])
        return fields

    projected = {}
    for first in batches:
        add_moments(projected, v4_weather(first), months, tuple(use_tails))
    tails = fit_weather_changes(tile.root, tile.training, tile.state, months, projected, strategy.members,
                                tile.latitude_slots, tile.longitude_slots, set(use_tails.values()))

    def v5_weather(start: int) -> dict[str, np.ndarray]:
        fields = v4_weather(start)
        for field, option in use_tails.items():
            fields[field] = apply_temperature(fields[field], fields["tas"], months, tails[option], field == "tasmin")
        return fields

    do_centers = night_only or bool(set(job.variants).intersection(CENTERS))
    do_events = "event-frequency" in job.variants
    observed, projected_events = {}, {}
    for first in batches:
        baseline = v5_weather(first)
        if do_centers:
            add_moments(observed, baseline, months, ("tasmin",) if night_only else FIELDS)
        if do_events:
            for field in EVENTS:
                counts = count_events(baseline[field], months.starts, field).sum(axis=0, dtype=np.uint16)
                if field not in projected_events:
                    projected_events[field] = np.zeros_like(counts)
                projected_events[field] += counts
    del baseline
    if do_centers:
        shifts = fit_centers(tile, observed, strategy.members)
        distribution = {field: (observed[field][..., MEAN] / strategy.members,
                                np.sqrt(np.maximum(observed[field][..., VARIANCE] / strategy.members, .25)))
                        for field in use_tails}
    if do_events:
        event_shifts = fit_event_adjustments(tile, projected_events, strategy.members)
    fitted = time.perf_counter() - started
    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)
    coords = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    totals = {}
    for first in batches:
        baseline = v5_weather(first)
        for name in job.variants:
            if name == "v5-replay":
                fields = baseline
            elif name == "event-frequency":
                fields = adjust_events(baseline, months, event_shifts)
            elif name == "night-center":
                fields = adjust_night(baseline, shifts["tasmin"], distribution["tasmin"], months, blend)
            else:
                fields = adjust_weather(baseline, shifts, distribution, months, blend, name)
            if any(not np.isfinite(values).all() for values in fields.values()):
                raise ValueError(f"{name} produced non-finite temperatures at latitude row {tile.first_row}")
            dataset = xr.Dataset({field: (DIMENSIONS, values) for field, values in fields.items()}, coords=coords)
            values = equivalent_annual_indices(dataset, history, group_years=tile.index_years, columns=columns)
            subtotal = values.fillna(0).astype(np.float64).sum(dim="realization")
            totals[name] = subtotal if first == 0 else totals[name] + subtotal
            del dataset, fields, values
    with xr.open_dataset(job.reference / f"{stem}-{V5_CHOICE}.nc") as reference:
        control = reference[list(columns)].load()
    for name, total in totals.items():
        values = (total / strategy.members).astype(np.float32)
        if name == "v5-replay":
            xr.testing.assert_equal(values, control)
        write_indices(values, paths[name])
    return {"row": tile.first_row, "seconds": time.perf_counter() - started, "preparation_seconds": fitted}


def score_run(run: Path, reference: Path, case: str, resolution: str, variants: tuple[str, ...],
              tiles: int, latitude: np.ndarray, longitude: np.ndarray) -> dict:
    native = resolution == "native"
    control = files_to_dataset(reference, V5_CHOICE, tiles)
    if native:
        truth = files_to_dataset(WORK / "improvement-v4" / f"native-{case}", "truth", tiles)
    else:
        with xr.open_dataset(WORK / "improvement/lite-validation-16" / f"{case}_lite_truth_indices.nc") as source:
            truth = source[list(CLIMX_INDEX_COLUMNS)].load().fillna(0)
    result = {}
    previous = json.loads((reference / "run.json").read_text())["scores"][V5_CHOICE]["indices"]
    for name in variants:
        computed = files_to_dataset(run, name, tiles)
        whole = xr.merge([control.drop_vars(list(computed.data_vars)), computed], join="exact")[list(CLIMX_INDEX_COLUMNS)]
        measured = sampled_score(truth, whole, latitude, longitude) if native else score_indices(truth, whole)
        result[name] = {"indices": measured, "summary": skill_summary(measured)}
        if name == "v5-replay":
            for index in previous:
                np.testing.assert_allclose(measured[index], previous[index], atol=1e-12, rtol=0.)
        logging.info("%s %s %s", case, name, result[name]["summary"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resolution", choices=("lite", "native"))
    parser.add_argument("case", choices=TRAIN_SCENARIOS)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=CENTERS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if "night-center" in args.variants and len(args.variants) != 1:
        parser.error("Evaluate the minimum-temperature-only candidate on its own")
    started = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    native = args.resolution == "native"
    stage = NATIVE_STAGE if native else LITE_STAGE
    folder = f"trial-{args.resolution}-{args.case}"
    reference = V5 / "confirmation" / folder
    base = WORK / "improvement-v4" / f"joint-{args.resolution}-{args.case}"
    from_v5 = json.loads((reference / "configuration.json").read_text())
    from_v4 = json.loads((base / "configuration.json").read_text())
    if from_v5["comparison"][V5_CHOICE] != V5_CHOICE.split("+"):
        raise ValueError("Expected the validated V5 weather model")
    training = tuple(from_v5["train"])
    if args.case in {*training, *from_v5["forcing_only_training"]}:
        raise ValueError("The target scenario must be fully withheld")
    latitude, longitude, lat_slots, lon_slots = grid(stage, training[0], native, True)
    state = learn_gmst(training, args.case, native=stage, lite=LITE,
                       lite_forcing_training=tuple(from_v5["forcing_only_training"]))
    strategy = replace(STRATEGIES["gated64"], members=from_v5["members"])
    plan = plan_members(state, training, strategy)
    verify_reference(base, from_v4, state, plan, lat_slots, lon_slots)
    ancillary = ancillary_sources(stage, training)
    if list(ancillary) != from_v5["ancillary_training"]:
        raise ValueError("V5 training data differ")
    if native:
        write_native_reference(official_file(NATIVE, HISTORICAL_SUFFIX), DEFAULT_CACHE, 12)
    variants = ("v5-replay", *args.variants)
    output = args.out or HERE / folder
    output.mkdir(parents=True, exist_ok=True)
    sources = (Path(__file__).resolve(), HERE / "temperature_events.py")
    config = {**from_v5, "thermal_candidates": list(variants),
              "candidate_sources": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in sources}}
    config_file = output / "configuration.json"
    if config_file.is_file() and json.loads(config_file.read_text()) != config:
        raise ValueError("Existing weather tiles were generated using different settings")
    write_json(config_file, config)
    size = from_v5["tile_size"]
    jobs = []
    for first in from_v5["tile_rows"]:
        rows = slice(first, first + size)
        core = WorkTile(stage, output, lat_slots[rows], lon_slots, latitude[rows], longitude, args.case,
                        training, ancillary, (strategy,), state, {strategy.name: plan}, first, from_v5["batch"],
                        native, True, from_v5["index_years"])
        jobs.append(Tile(core, reference, from_v5["monthly_projection"], variants))
    logging.info("%s %s started for %d tiles", args.resolution, args.case, len(jobs))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        unfinished = [pool.submit(run_tile, job) for job in jobs]
        for i, future in enumerate(as_completed(unfinished), 1):
            logging.info("%d/%d %s", i, len(jobs), future.result())
    scores = score_run(output, reference, args.case, args.resolution, variants, len(jobs), lat_slots, lon_slots)
    write_json(output / "run.json", {"scores": scores, "configuration": config,
                                     "elapsed_seconds": time.perf_counter() - started})


if __name__ == "__main__":
    main()
