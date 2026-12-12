"""Recalculate independent native weather tiles from the saved calibration settings."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import xarray as xr

from prepare_thresholds import LITE, NATIVE_STAGE
from future_model import learn_gmst
from model_v3 import STRATEGIES, plan_members
from run_v4 import WeatherTile, WorkTile, grid, run_tile
from verify_parquet import CLIMX_INDEX_COLUMNS
from climx_analog import write_json


SAMPLES = ((75, (12, 48, 90, 188)), (134, (16, 72, 132, 224)))


def replay(source: Path, output: Path, config: dict) -> None:
    train = tuple(config["train"])
    climate = learn_gmst(train, config["target"], native=NATIVE_STAGE, lite=LITE,
                         lite_forcing_training=tuple(config["forcing_only_training"]))
    strategy = STRATEGIES["gated64"]
    plan = plan_members(climate, train, strategy)
    with np.load(source / "emulator_parameters.npz") as saved:
        np.testing.assert_array_equal(climate.projected, saved["forecast_gmst_kelvin"])
        np.testing.assert_array_equal(plan.assignments, saved["assignments"])
    lat, lon, ys, xs = grid(NATIVE_STAGE, train[0], True, False)
    jobs = []
    for first, columns in SAMPLES:
        take = slice(first, first + 2)
        columns = np.asarray(columns)
        tile = WorkTile(NATIVE_STAGE, output, ys[take], xs[columns], lat[take], lon[columns],
                        config["target"], train, tuple(config["ancillary_training"]), (strategy,),
                        climate, {strategy.name: plan}, first, config["batch"], True, False,
                        config["index_years"])
        jobs.append(WeatherTile(tile, {"joint": config["comparison"]["v4"]}, False))
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        for result in pool.map(run_tile, jobs):
            print(result, flush=True)


def check(source: Path, output: Path, config: dict) -> dict:
    differences = dict.fromkeys(CLIMX_INDEX_COLUMNS, 0.)
    row_count = config["tile_size"]
    locations = 0
    for first, columns in SAMPLES:
        with xr.open_dataset(output / f"tile-{first:03d}-joint.nc") as independent:
            for row in range(first, first + 2):
                original = row // row_count * row_count
                with xr.open_dataset(source / f"tile-{original:03d}-v4.nc") as predicted:
                    for index in CLIMX_INDEX_COLUMNS:
                        expected = predicted[index].isel(lat=row - original, lon=list(columns)).values
                        actual = independent[index].isel(lat=row - first).values
                        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0.)
                        differences[index] = max(differences[index], float(np.max(np.abs(expected - actual))))
                locations += len(columns)
    return {"grid_locations": locations, "years": 86, "indices": len(differences),
            "maximum_absolute_error": max(differences.values()), "differences": differences}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    config = json.loads((args.source / "configuration.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.check_only:
        replay(args.source, args.out, config)
        return
    result = check(args.source, args.out, config)
    write_json(args.out / "verification.json", result)
    print(result)


if __name__ == "__main__":
    main()
