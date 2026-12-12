"""Run matched daily-temperature season and quantile response experiments."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from seasonal_response import HERE, MODES, THERMAL, alter, fit
from run_temperature import (
    DIMENSIONS, Months, RAIN, THERMAL_COLUMNS, TRAIN_SCENARIOS, V8, baseline_paths, calendar_layout,
    equivalent_annual_indices, historical_weather, history_for, indices_xclim, matched_jobs, projected_calendar,
    read, safe_workers, sampled_score, skill_summary, tile_files, write_indices, write_json,
)

V10 = "initialized-region"


def trial(job, baseline, modes, replay):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    paths = {mode: tile.output / f"{stem}-{mode}.nc" for mode in modes}
    receipt = tile.output / f"{stem}-check.json"
    if receipt.is_file() and all(path.is_file() for path in paths.values()):
        return read(receipt)
    started = time.monotonic()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    pack = {name: fit(tile, name, MODES[1] in modes and name != "tas") for name in THERMAL}
    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)
    weather = historical_weather(job, layout, months)
    elapsed_fit = time.monotonic() - started
    totals = {}
    when = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    count = tile.options[0].members
    for first in range(0, count, tile.batch):
        _, base = next(weather(first, (V8,)))
        for mode in (*modes, V8) if replay else modes:
            generated = base if mode == V8 else alter(base, pack, tile, layout, first, mode == MODES[1])
            if not all(np.isfinite(values).all() for values in generated.values()):
                raise ValueError(f"{mode}: invalid temperature field")
            labeled = xr.Dataset({field: (DIMENSIONS, value) for field, value in generated.items()}, coords=when)
            indices = equivalent_annual_indices(labeled, history, group_years=tile.index_years, columns=THERMAL_COLUMNS)
            sub = indices.fillna(0).astype(np.float64).sum("realization")
            totals[mode] = sub if mode not in totals else totals[mode] + sub
    if replay:
        v8, _, _ = baseline_paths(tile.target)
        with xr.open_dataset(v8 / f"{stem}-{V8}.nc") as old:
            values = (totals.pop(V8) / count).astype(np.float32)
            xr.testing.assert_equal(values[list(THERMAL_COLUMNS)], old[list(THERMAL_COLUMNS)])
    # The V10 initialization rule also defines these candidates' 2015 daily weather.
    with xr.open_dataset(baseline / f"{stem}-{V10}.nc") as day_zero:
        for mode, total in totals.items():
            result = (total / count).astype(np.float32)[list(THERMAL_COLUMNS)]
            finished = xr.concat([day_zero[list(THERMAL_COLUMNS)].isel(time=[0]), result.isel(time=slice(1, None))],
                                 dim="time").transpose("time", "lat", "lon")
            write_indices(finished, paths[mode])
    outcome = {
        "row": tile.first_row, "training": list(tile.training), "replayed_v8_temperature": replay,
        "fit_seconds": elapsed_fit, "elapsed_seconds": time.monotonic() - started,
        "mean_abs_response_kelvin_per_kelvin": {
            name: [est.median_correction, est.tail_correction] for name, est in pack.items()
        },
    }
    write_json(receipt, outcome)
    return outcome


def evaluate(baseline, output, configuration, modes):
    target = configuration["target"]
    _, _, truth = baseline_paths(target)
    rows = configuration["tile_rows"]
    observed = tile_files(truth, "truth", rows)
    v10 = tile_files(baseline, V10, rows)
    lat, lon = (np.asarray(configuration[key]) for key in ("used_latitude_indices", "longitude_indices"))
    scores = {"v10": sampled_score(observed, v10, lat, lon)}
    for mode in modes:
        thermal = tile_files(output, mode, rows)
        combined = xr.merge([v10[list(RAIN)], thermal], join="exact")
        scores[mode] = sampled_score(observed, combined, lat, lon)
    for mode, scores_for_mode in scores.items():
        print(target, mode, skill_summary(scores_for_mode), flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TRAIN_SCENARIOS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--replay-rows", type=int, nargs="*", default=[])
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out.resolve()
    control = HERE.parent / "improvement-v10" / f"region-confirm-{args.target}"
    v10 = read(control / "run.json")["configuration"]
    jobs, config = matched_jobs(args.target, output, rows=args.rows)
    invariant = ("target", "train", "members", "batch", "index_years", "latitude_indices", "longitude_indices",
                 "fitted_gmst_from", "donor_sources")
    if any(config[key] != v10[key] for key in invariant):
        raise ValueError("Thermal experiment does not share the V10 validation setup")
    config.update(
        modes=args.modes, used_latitude_indices=np.concatenate([job.core.latitude_slots for job in jobs]).tolist(),
        control_sha256=hashlib.sha256((control / "run.json").read_bytes()).hexdigest(),
        sources={name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                 for name in ("seasonal_response.py", "run_seasonal.py")},
    )
    manifest = output / "configuration.json"
    if manifest.is_file() and read(manifest) != config:
        raise ValueError("A different seasonal experiment already occupies the output")
    write_json(manifest, config)
    began = time.monotonic()
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(trial, job, control, tuple(args.modes), job.core.first_row in args.replay_rows) for job in jobs]
        for count, done in enumerate(as_completed(pending), 1):
            print(f"{args.target} season {count}/{len(jobs)} {done.result()}", flush=True)
    scores = evaluate(control, output, config, args.modes)
    write_json(output / "run.json", {"configuration": config, "scores": scores,
                                     "elapsed_seconds": time.monotonic() - began})


if __name__ == "__main__":
    main()
