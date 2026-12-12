"""Resume verified native tiles with smaller batches of calendar years."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import logging
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from prepare_thresholds import LITE, NATIVE_STAGE, WORK
from climx_analog import write_json
from future_model import learn_gmst
from index_cache import validate_cache
from model_v3 import STRATEGIES, plan_members
from run_v4 import WeatherTile, WorkTile, get_results, grid, run_tile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reuse-native-indices", type=Path, required=True)
    parser.add_argument("--equivalence", type=Path, required=True)
    parser.add_argument("--index-years", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tail", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    started = time.perf_counter()
    config = json.loads((args.out / "configuration.json").read_text())
    proof = json.loads(args.equivalence.read_text())
    if not proof["exact"] or set(proof["groups"]) != {args.index_years, config["index_years"]}:
        raise ValueError("Both execution layouts must produce identical official indices")
    for relative, expected in config["sources"].items():
        if hashlib.sha256((WORK / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"The forecast source {relative} differs from the saved tiles")
    target = config["target"]
    training = tuple(config["train"])
    climate = learn_gmst(training, target, native=NATIVE_STAGE, lite=LITE,
                         lite_forcing_training=tuple(config["forcing_only_training"]))
    strategy = STRATEGIES["gated64"]
    if config["members"] != strategy.members:
        raise ValueError("The forecast uses a different ensemble")
    plan = plan_members(climate, training, strategy)
    with np.load(args.out / "emulator_parameters.npz") as saved:
        np.testing.assert_array_equal(saved["forecast_gmst_kelvin"], climate.projected)
        np.testing.assert_array_equal(saved["assignments"], plan.assignments)
        np.testing.assert_array_equal(saved["donor_states"], plan.states)
    validate_cache(args.reuse_native_indices, config, climate, plan)
    latitude, longitude, ys, xs = grid(NATIVE_STAGE, training[0], True, False)
    tile_size = config["tile_size"]
    first_rows = list(range(0, len(latitude), tile_size))
    output = args.out
    if args.tail:
        first_rows = first_rows[-args.tail:][::-1]
        output = args.out / "parallel-tail"
        output.mkdir(exist_ok=True)
    total = len(first_rows)
    queue = []
    for first in first_rows:
        if (args.out / f"tile-{first:03d}-v4.nc").is_file():
            continue
        region = slice(first, first + tile_size)
        core = WorkTile(NATIVE_STAGE, output, ys[region], xs, latitude[region], longitude,
                        target, training, tuple(config["ancillary_training"]), (strategy,), climate,
                        {strategy.name: plan}, first, config["batch"], True, False, args.index_years)
        queue.append(WeatherTile(core, config["comparison"], True, args.reuse_native_indices,
                                 config["monthly_projection"]))
    preserved = total - len(queue)
    logging.info("%s resumed from %d/%d tiles with %d official index years in memory",
                 target, preserved, total, args.index_years)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(run_tile, job) for job in queue]
        for count, result in enumerate(as_completed(tasks), 1):
            tile = result.result()
            if args.tail:
                filename = f"tile-{tile['row']:03d}-v4.nc"
                try:
                    (args.out / filename).hardlink_to(output / filename)
                except FileExistsError:
                    pass
            if count % 4 == 0 or count == len(queue):
                logging.info("%s %d/%d tiles in %.1fs %s", target, preserved + count,
                             total, time.perf_counter() - started, tile)
    if args.tail:
        return
    record = get_results(SimpleNamespace(target=target, out=args.out), total, ys, xs)
    record["configuration"] = config
    record["execution_index_years"] = args.index_years
    record["elapsed_seconds"] = time.perf_counter() - started
    write_json(args.out / "run.json", record)


if __name__ == "__main__":
    main()
