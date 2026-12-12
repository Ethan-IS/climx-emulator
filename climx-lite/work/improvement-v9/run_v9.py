"""Generate native daily precipitation and calculate ClimX indices for V9."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from reference_v9 import ADDITIONAL_HOLDOUT, TEST_SCENARIO, TRAIN_SCENARIOS, WORK, matched_jobs, v7_reference
from prepare_aerosols import CACHE as AEROSOL_CACHE
from rain_aerosol import MODES, calibrated, fit_aerosol_effects
from run_v8 import (
    DIMENSIONS, RAIN, Months, calendar_layout, digest, equivalent_annual_indices, history_for, indices_xclim,
    projected_calendar, read, safe_workers, write_indices, write_json,
)
from run_v7 import V4_METHODS, WeatherTile, correct_days, estimate_corrections, fit_weather_changes, summarize_field, weather_batch
from calibrate_spells import Adjustment, adjust, fit_adjustment, fit_targets
from model_v3 import Calibration, DailyTileModel, daily_arrays, estimate_rain_anchors, frequencies
from future_model import estimate_tile_moments
from calibrate_v5 import apply_rain
from rain_spells import seasons, summarize


BASE = "v8"
SOURCE_FILES = (
    "improvement-v9/reference_v9.py", "improvement-v9/prepare_aerosols.py",
    "improvement-v9/rain_aerosol.py", "improvement-v9/run_v9.py",
)


def rain_baseline(job, layout, months):
    """Replay V7/V8's precipitation branch using only the rain analog bank."""
    tile = job.core
    strategy = tile.options[0]
    plan = tile.plans[strategy.name]
    selection = tile.root, tile.training, tile.state
    grid = tile.latitude_slots, tile.longitude_slots
    moments = estimate_tile_moments(*selection, *grid, ancillary_training=tile.ancillary_training)
    anchors = estimate_rain_anchors(*selection, plan, moments[3], frequencies(plan), *grid)
    trajectories = np.stack([tile.state.training[name] for name in tile.training])
    low, high = trajectories.min(axis=0), trajectories.max(axis=0)
    distance = np.maximum(low - tile.state.projected, tile.state.projected - high).clip(0.)
    weight = (.65 * np.exp(-.5 * (distance / .40) ** 2)).astype(np.float32)
    bank = {"pr": daily_arrays(tile.root, plan, "pr", *grid)}
    model = DailyTileModel(moments, bank, Calibration({}, anchors, weight), None)
    projection = None if job.daily_projection else months
    method = V4_METHODS["pr"]
    request = WeatherTile(tile, {"v4": {"pr": method}}, False, monthly_projection=projection is not None)
    offsets = estimate_corrections(request, model, layout, months)

    def v4(first):
        values = weather_batch(tile, model, layout, first, ("pr",), ancillary=False, monthly=projection)["pr"]
        return correct_days(values, offsets["pr", method], "pr", months, None)

    summary = None
    for first in range(0, strategy.members, tile.batch):
        next_sum = summarize_field("pr", v4(first), months.starts)
        summary = next_sum if summary is None else summary + next_sum
    tails = fit_weather_changes(*selection, months, {"pr": summary}, strategy.members, *grid, {"storm-excess"})

    def v6(first):
        return apply_rain(v4(first), months, None, tails["storm-excess"])

    return v6


def base_parameters(job, raw, slots: np.ndarray, reference: Path | None) -> Adjustment:
    tile = job.core
    if reference is not None:
        filename = reference / f"tile-{tile.first_row:03d}-rain-parameters.npz"
        with np.load(filename, allow_pickle=False) as saved:
            return Adjustment(**{name: saved[name] for name in Adjustment.__dataclass_fields__})

    summary = None
    members = tile.options[0].members
    for first in range(0, members, tile.batch):
        counts = summarize(raw(first), slots, 86 * 4)
        summary = counts if summary is None else summary + counts
    return fit_adjustment(fit_targets(tile), summary, members)


def fit_tile(job, modes: tuple[str, ...], reference: Path | None, replay: bool) -> dict:
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    names = (*modes, BASE) if replay or reference is None else modes
    paths = {name: tile.output / f"{stem}-{name}.nc" for name in names}
    params = tile.output / f"{stem}-aerosol-parameters.npz"
    receipt = tile.output / f"{stem}-check.json"
    if receipt.is_file() and params.is_file() and all(path.is_file() for path in paths.values()):
        return read(receipt)
    started = time.monotonic()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    slots = layout[0] * 4 + seasons(layout[2])
    raw = rain_baseline(job, layout, months)
    prior = base_parameters(job, raw, slots, reference)
    effects, info = fit_aerosol_effects(tile, modes)
    adjustments = {name: calibrated(prior, effects[name]) for name in modes}
    if BASE in names:
        adjustments[BASE] = prior
    fit_seconds = time.monotonic() - started
    history = history_for(tile)
    indices_xclim._PERCENTILE_CACHE.clear()
    coords = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    members = tile.options[0].members
    totals = {}
    for first in range(0, members, tile.batch):
        rain = raw(first)
        for name in names:
            forecast = adjust(rain, slots, adjustments[name], 1., 1.)
            if not np.isfinite(forecast).all() or np.any(forecast < 0.):
                raise ValueError(f"Invalid daily forecast in {name}")
            daily = xr.Dataset({"pr": (DIMENSIONS, forecast)}, coords=coords)
            annual = equivalent_annual_indices(daily, history, group_years=tile.index_years, columns=RAIN)
            subtotal = annual.fillna(0).astype(np.float64).sum("realization")
            totals[name] = subtotal if first == 0 else totals[name] + subtotal
            del annual, daily, forecast
    for name, total in totals.items():
        output = (total / members).astype(np.float32)
        if name == BASE and replay and reference is not None:
            with xr.open_dataset(reference / f"{stem}-v7.nc") as expected:
                xr.testing.assert_equal(output, expected[list(RAIN)])
        write_indices(output, paths[name])

    parameters = {f"{name}-{key}": value for name, adjustment in adjustments.items() for key, value in vars(adjustment).items()}
    temporary = params.with_suffix(".pending.npz")
    np.savez_compressed(temporary, **parameters)
    temporary.replace(params)
    result = {"row": tile.first_row, "fit_seconds": fit_seconds, "seconds": time.monotonic() - started,
              "exact_v8_rain_replay": replay and reference is not None, "aerosol_effects": info}
    write_json(receipt, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--replay-rows", type=int, nargs="+", default=[0])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.variants)) != len(args.variants):
        parser.error("Use distinct variants and a positive number of workers")
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, config = matched_jobs(args.target, args.out, args.reference, args.rows)
    source = (args.reference or v7_reference(args.target)) if args.target != ADDITIONAL_HOLDOUT else None
    names = tuple(args.variants)
    config.update(aerosol_methods=list(names), replay_rows=args.replay_rows,
                  aerosol_training={case: read(AEROSOL_CACHE / case / "configuration.json") for case in config["train"]},
                  aerosol_inference=read(AEROSOL_CACHE / args.target / "configuration.json"),
                  v9_sources={name: digest(WORK / name) for name in SOURCE_FILES})
    manifest = args.out / "configuration.json"
    if manifest.is_file() and read(manifest) != config:
        raise ValueError("Existing tiles were computed with a different V9 configuration")
    write_json(manifest, config)
    since = time.monotonic()
    for row in args.replay_rows:
        if row not in config["tile_rows"] and args.rows is None:
            parser.error(f"Invalid parity-check tile {row}")
    done = 0
    while done < len(jobs):
        wave = jobs[done:done + safe_workers(args.workers)]
        with ProcessPoolExecutor(max_workers=len(wave), mp_context=multiprocessing.get_context("spawn")) as pool:
            active = [pool.submit(fit_tile, job, names, source, job.core.first_row in args.replay_rows) for job in wave]
            for future in as_completed(active):
                result = future.result()
                done += 1
                print(f"{args.target} daily rain {done}/{len(jobs)} {result}", flush=True)
    write_json(args.out / "run.json", {"configuration": config, "elapsed_seconds": time.monotonic() - since})


if __name__ == "__main__":
    main()
