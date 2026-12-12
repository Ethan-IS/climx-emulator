"""Independently recalculate native V6 weather and official indices at sample cells."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path

import numpy as np
import xarray as xr

from run_v6 import (
    CLIMX_INDEX_COLUMNS, JOINT, LITE, NATIVE_STAGE, STRATEGIES, Tile, WorkTile, grid, learn_gmst,
    plan_members, run_tile, write_json,
)


SAMPLES = ((75, (12, 48, 90, 188)), (134, (16, 72, 132, 224)))


def generate(source: Path, output: Path, config: dict, index_years: int) -> None:
    training = tuple(config["train"])
    auxiliary = tuple(config["ancillary_training"])
    state = learn_gmst(training, config["target"], native=NATIVE_STAGE, lite=LITE,
                       lite_forcing_training=tuple(config["forcing_only_training"]))
    state = replace(state, holdout_observed=None)
    strategy = replace(STRATEGIES["gated64"], members=config["members"])
    plan = plan_members(state, training, strategy)
    with np.load(source / "emulator_parameters.npz") as parameters:
        np.testing.assert_array_equal(state.projected, parameters["forecast_gmst_kelvin"])
        np.testing.assert_array_equal(plan.assignments, parameters["assignments"])
        np.testing.assert_array_equal(plan.states, parameters["donor_states"])
        if tuple(zip(parameters["donor_sources"], parameters["donor_years"], strict=True)) != plan.entries:
            raise ValueError("Replayed weather used different ensemble members")
    lat, lon, latitude, longitude = grid(NATIVE_STAGE, training[0], True, False)
    jobs = []
    for first, sample in SAMPLES:
        rows, columns = slice(first, first + 2), np.asarray(sample)
        work = WorkTile(NATIVE_STAGE, output, latitude[rows], longitude[columns], lat[rows], lon[columns],
                        config["target"], training, auxiliary, (strategy,), state, {strategy.name: plan},
                        first, config["batch"], True, False, index_years)
        jobs.append(Tile(work, (JOINT,), True, daily_projection=True))
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=multiprocessing.get_context("spawn")) as pool:
        for timing in pool.map(run_tile, jobs):
            print(timing, flush=True)


def compare(source: Path, output: Path, config: dict) -> dict:
    count = 0
    errors = dict.fromkeys(CLIMX_INDEX_COLUMNS, 0.)
    for first, columns in SAMPLES:
        with xr.open_dataset(output / f"tile-{first:03d}-{JOINT}.nc") as direct:
            for row in (first, first + 1):
                start = row // config["tile_size"] * config["tile_size"]
                with xr.open_dataset(source / f"tile-{start:03d}-{JOINT}.nc") as stored:
                    original = stored.isel(lat=row-start, lon=list(columns))
                    computed = direct.isel(lat=row-first)
                    np.testing.assert_array_equal(computed.lat, original.lat)
                    np.testing.assert_array_equal(computed.lon, original.lon)
                    np.testing.assert_array_equal(computed.time, original.time)
                    for index in CLIMX_INDEX_COLUMNS:
                        np.testing.assert_allclose(computed[index], original[index], atol=5e-5, rtol=0.)
                        error = float(np.max(np.abs(computed[index].values - original[index].values)))
                        errors[index] = max(errors[index], error)
                count += len(columns)
    return {"grid_locations": count, "years": 86, "indices": len(errors),
            "maximum_absolute_error": max(errors.values()), "differences": errors}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--index-years", type=int, default=85)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.source / "configuration.json").read_text())
    shared = {key: value for key, value in config.items() if key != "tile_rows"}
    saved = args.out / "replay-configuration.json"
    if saved.exists() and json.loads(saved.read_text()) != shared:
        raise ValueError("The replay directory belongs to a different weather model")
    write_json(saved, shared)
    if args.verify:
        result = compare(args.source, args.out, config)
        write_json(args.out / "verification.json", result)
        print(result, flush=True)
    else:
        generate(args.source, args.out, config, args.index_years)


if __name__ == "__main__":
    main()
