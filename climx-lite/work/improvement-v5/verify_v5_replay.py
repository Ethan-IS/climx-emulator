"""Independently regenerate the native weather and all fifteen organizer indices."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path

import numpy as np
import xarray as xr

from run_v5 import (
    CLIMX_INDEX_COLUMNS, LITE, NATIVE_STAGE, STRATEGIES, Comparison, WeatherExperiment, WorkTile,
    grid, learn_gmst, plan_members, run_tile, verify_reference, write_json,
)


SAMPLES = ((75, (12, 48, 90, 188)), (134, (16, 72, 132, 224)))


def calculate(reference: Path, output: Path, variant: str) -> None:
    configuration = json.loads((reference / "configuration.json").read_text())
    training = tuple(configuration["train"])
    auxiliary = tuple(configuration["ancillary_training"])
    needed = tuple(configuration["forcing_only_training"])
    target = configuration["target"]
    climate = learn_gmst(training, target, native=NATIVE_STAGE, lite=LITE, lite_forcing_training=needed)
    strategy = replace(STRATEGIES["gated64"], members=configuration["members"])
    plan = plan_members(climate, training, strategy)
    lat, lon, ys, xs = grid(NATIVE_STAGE, training[0], True, False)
    verify_reference(reference, configuration, climate, plan, ys, xs)
    jobs = []
    for first, selected in SAMPLES:
        rows, columns = slice(first, first + 2), np.asarray(selected)
        tile = WorkTile(NATIVE_STAGE, output, ys[rows], xs[columns], lat[rows], lon[columns],
                        target, training, auxiliary, (strategy,), climate, {strategy.name: plan}, first,
                        configuration["batch"], True, False, configuration["index_years"])
        jobs.append(WeatherExperiment(tile, (Comparison("v5", tuple(variant.split("+"))),),
                                      reference, True, True, False, False))
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=multiprocessing.get_context("spawn")) as pool:
        for report in pool.map(run_tile, jobs):
            print(report, flush=True)


def verify(source: Path, output: Path) -> dict:
    configuration = json.loads((source / "configuration.json").read_text())
    invariant_errors = dict.fromkeys(CLIMX_INDEX_COLUMNS, 0.)
    tile_size = configuration["tile_size"]
    locations = 0
    for first, longitudes in SAMPLES:
        with xr.open_dataset(output / f"tile-{first:03d}-v5.nc") as direct:
            for row in (first, first + 1):
                start = row // tile_size * tile_size
                with xr.open_dataset(source / f"tile-{start:03d}-v5.nc") as cached:
                    nearest = cached.isel(lat=row - start, lon=list(longitudes))
                    for column in CLIMX_INDEX_COLUMNS:
                        replayed = direct[column].isel(lat=row - first).values
                        expected = nearest[column].values
                        np.testing.assert_array_equal(replayed, expected)
                        invariant_errors[column] = max(invariant_errors[column], float(np.abs(replayed - expected).max()))
                locations += len(longitudes)
    return {"grid_locations": locations, "years": 86, "indices": len(invariant_errors),
            "maximum_absolute_error": max(invariant_errors.values()), "errors": invariant_errors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configuration = args.out / "variant.json"
    definition = {"variant": args.variant, "reference": str(args.reference)}
    if configuration.is_file() and json.loads(configuration.read_text()) != definition:
        raise ValueError("The replay directory contains a different weather configuration")
    write_json(configuration, definition)
    if args.verify:
        selected = json.loads((args.verify / "configuration.json").read_text())["comparison"]["v5"]
        if args.variant.split("+") != selected:
            raise ValueError("The replay method differs from the delivered model")
        result = verify(args.verify, args.out)
        write_json(args.out / "verification.json", result)
        print(result, flush=True)
    else:
        calculate(args.reference, args.out, args.variant)


if __name__ == "__main__":
    main()
