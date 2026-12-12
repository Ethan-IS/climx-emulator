"""Recheck training-only daily temperature centering under the V7 holdout settings."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import xarray as xr


HERE = Path(__file__).resolve().parent
V7 = HERE.parent
WORK = V7.parent
sys.path[:0] = [str(V7), str(WORK / "improvement-next")]

from run_v7 import (
    CLIMX_INDEX_COLUMNS, DIMENSIONS, EVENTS, RAIN, TEMPERATURE, V4_METHODS, Months, WeatherTile,
    adjust_events, apply_temperature, calendar_layout, correct_days, count_events, equivalent_annual_indices,
    estimate_corrections, files_to_dataset, fit_event_adjustments, fit_weather_changes, history_for,
    indices_xclim, jobs_for, native_reference, projected_calendar, sampled_score, skill_summary,
    train_tile, weather_batch, write_indices, write_json,
)
from calibrate_daily import climate_fit
from thermal_balance import MonthBlend, V5_TAILS, add_moments, adjust_weather, fit_centers
from weather_moments import MEAN, VARIANCE


BASE = "v7"
VARIANTS = ("diurnal-center", "support-weighted-center")
COLUMNS = tuple(name for name in CLIMX_INDEX_COLUMNS if name not in RAIN)
RELEASE_SETTINGS = ("target", "train", "forcing_only_training", "ancillary_training", "members",
                    "latitude_indices", "longitude_indices", "batch", "tile_size", "daily_projection", "release")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def fit_baseline(job, layout, months):
    tile = job.core
    strategy = tile.options[0]
    projection = None if job.daily_projection else months
    model = train_tile(tile.root, tile.training, tile.state, tile.plans[strategy.name], strategy,
                       tile.latitude_slots, tile.longitude_slots, ancillary_training=tile.ancillary_training,
                       include_ancillary=False)
    methods = {name: V4_METHODS[name] for name in EVENTS}
    request = WeatherTile(tile, {"v4": methods}, False, monthly_projection=projection is not None)
    corrections = estimate_corrections(request, model, layout, months)

    def v4(first):
        weather = weather_batch(tile, model, layout, first, TEMPERATURE, ancillary=False, monthly=projection)
        for name, method in methods.items():
            weather[name] = correct_days(weather[name], corrections[name, method], name, months, weather["tas"])
        return weather

    batches = range(0, strategy.members, tile.batch)
    observed = {}
    for first in batches:
        add_moments(observed, v4(first), months, tuple(EVENTS))
    tails = fit_weather_changes(tile.root, tile.training, tile.state, months, observed, strategy.members,
                                tile.latitude_slots, tile.longitude_slots, set(V5_TAILS.values()))

    def v5(first):
        weather = v4(first)
        for name, method in V5_TAILS.items():
            weather[name] = apply_temperature(weather[name], weather["tas"], months, tails[method], name == "tasmin")
        return weather

    event_counts = {}
    for first in batches:
        weather = v5(first)
        for name in EVENTS:
            count = count_events(weather[name], months.starts, name).sum(axis=0, dtype=np.uint16)
            if name in event_counts:
                event_counts[name] += count
            else:
                event_counts[name] = count
    events = fit_event_adjustments(tile, event_counts, strategy.members)

    def v7(first):
        return adjust_events(v5(first), months, events)

    return v7


def check_tile(job, reference: Path) -> dict:
    tile = job.core
    began = time.monotonic()
    stem = f"tile-{tile.first_row:03d}"
    names = (*VARIANTS, BASE) if job.replay else VARIANTS
    paths = {name: tile.output / f"{stem}-{name}.nc" for name in names}
    if all(path.is_file() for path in paths.values()):
        return {"row": tile.first_row, "cached": True}
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    baseline = fit_baseline(job, layout, months)
    members = tile.options[0].members
    batches = range(0, members, tile.batch)
    observed = {}
    for first in batches:
        add_moments(observed, baseline(first), months, TEMPERATURE)
    shifts = fit_centers(tile, observed, members)
    distribution = {name: (observed[name][..., MEAN] / members,
                           np.sqrt(np.maximum(observed[name][..., VARIANCE] / members, .25))) for name in EVENTS}
    support = np.repeat(climate_fit(tile.state, tile.training).support, 12)[:, None, None]
    gated = {name: shift * (.15 + .85 * support) for name, shift in shifts.items()}
    fitted = time.monotonic() - began
    del observed

    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)
    coordinates = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    totals = {}
    for first in batches:
        weather = baseline(first)
        for name in names:
            adjusted = weather if name == BASE else adjust_weather(
                weather, shifts if name == VARIANTS[0] else gated, distribution, months, blend, VARIANTS[0]
            )
            if not all(np.isfinite(values).all() for values in adjusted.values()):
                raise ValueError("Non-finite daily temperatures")
            daily = xr.Dataset({field: (DIMENSIONS, values) for field, values in adjusted.items()}, coords=coordinates)
            indices = equivalent_annual_indices(daily, history, group_years=tile.index_years, columns=COLUMNS)
            total = indices.fillna(0).astype(np.float64).sum(dim="realization")
            totals[name] = total if first == 0 else totals[name] + total
            del adjusted, daily, indices
    for name, total in totals.items():
        model = (total / members).astype(np.float32)
        if name == BASE:
            with xr.open_dataset(reference / f"{stem}-{BASE}.nc") as expected:
                xr.testing.assert_equal(model, expected[list(COLUMNS)])
        write_indices(model, paths[name])
    return {"row": tile.first_row, "fitting_seconds": fitted, "seconds": time.monotonic() - began,
            "exact_v7_thermal_replay": job.replay}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("ssp126", "ssp370"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    start = time.monotonic()
    args.reference = WORK / "improvement-v6" / f"extended-{args.case}"
    args.out = HERE / f"thermal-{args.case}"
    args.variants, args.rows, args.replay_rows = [BASE], None, [0]
    args.full_weather, args.index_years = False, 20
    reference = V7 / f"validation-{args.case}"
    prior = read(reference / "run.json")
    jobs, config = jobs_for(args, native_reference(args.reference))
    if any(config[name] != prior["configuration"][name] for name in RELEASE_SETTINGS):
        raise ValueError("The temperature comparison changed the V7 holdout settings")
    code = (Path(__file__), WORK / "improvement-next/thermal_balance.py")
    config.update(thermal_candidates=list(VARIANTS),
                  trial_sources={str(path.name): hashlib.sha256(path.read_bytes()).hexdigest() for path in code})
    args.out.mkdir(exist_ok=True)
    manifest = args.out / "configuration.json"
    if manifest.exists() and read(manifest) != config:
        raise ValueError("The existing trial was generated under different settings")
    write_json(manifest, config)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        outputs = [pool.submit(check_tile, job, reference) for job in jobs]
        for index, output in enumerate(as_completed(outputs), 1):
            print(args.case, index, "/", len(jobs), output.result(), flush=True)

    count = len(jobs)
    v7 = files_to_dataset(reference, BASE, count)
    truth = files_to_dataset(WORK / "improvement-v4" / f"native-{args.case}", "truth", count)
    coords = tuple(np.asarray(config[key]) for key in ("latitude_indices", "longitude_indices"))
    scores = {BASE: sampled_score(truth, v7, *coords)}
    np.testing.assert_allclose([scores[BASE][name] for name in prior["scores"][BASE]],
                               list(prior["scores"][BASE].values()), atol=1e-12, rtol=0.)
    for name in VARIANTS:
        candidate = files_to_dataset(args.out, name, count)
        forecast = xr.merge([v7[list(RAIN)], candidate], join="exact")[list(CLIMX_INDEX_COLUMNS)]
        scores[name] = sampled_score(truth, forecast, *coords)
        print(args.case, name, skill_summary(scores[name]), flush=True)
    write_json(args.out / "run.json", {"scores": scores, "configuration": config,
                                     "elapsed_seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
