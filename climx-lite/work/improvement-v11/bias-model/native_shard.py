"""Extend a native V11 run without sharing active tile outputs."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing
from pathlib import Path

from regional_temperature import MODES
from run_v11 import TEST_SCENARIO, checked_inputs, read, run_tile, safe_workers, write_json


def verify_fold(full, subset):
    layout = {"tile_rows", "used_latitude_indices", "modes"}
    if (any(subset[key] != value for key, value in full.items() if key not in layout)
            or not set(full["modes"]).issubset(subset["modes"])
            or not set(subset["tile_rows"]).issubset(full["tile_rows"])):
        raise ValueError("The shard does not use the same native V11 model")


def link_new(source, destination):
    try:
        destination.hardlink_to(source)
    except FileExistsError:
        pass


def adopt(shard, production, row, modes):
    stem = f"tile-{row:03d}"
    token = f"{stem}-check.json"
    if read(shard / token)["row"] != row:
        raise ValueError(f"Unexpected tile receipt at {stem}")
    for mode in modes:
        name = f"{stem}-{mode}.nc"
        link_new(shard / name, production / name)
    link_new(shard / token, production / token)


def reserved(value):
    flag, separator, count = value.rpartition("=")
    if not separator or not count.isdecimal() or int(count) < 1:
        raise argparse.ArgumentTypeError("Expected a completion marker followed by = and a worker count")
    return Path(flag), int(count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", choices=MODES)
    action.add_argument("--import-from", type=Path, nargs="+")
    action.add_argument("--scratch", type=Path)
    action.add_argument("--complete-from", type=Path, nargs="+")
    parser.add_argument("--first", type=int, default=148)
    parser.add_argument("--last", type=int, default=190)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reserve", type=reserved, nargs="*", default=[])
    args = parser.parse_args()
    production = args.production.resolve()
    manifest = production / "configuration.json"
    if args.prepare:
        production.mkdir(parents=True, exist_ok=True)
        jobs, config = checked_inputs(TEST_SCENARIO, production, None)
        config.update(modes=[args.prepare], used_latitude_indices=[int(i) for job in jobs for i in job.core.latitude_slots])
        if manifest.is_file() and read(manifest) != config:
            raise ValueError("Existing production forecast uses a different model")
        if not manifest.is_file():
            write_json(manifest, config)
        return
    config = read(manifest)
    modes = tuple(config["modes"])
    if config["target"] != TEST_SCENARIO or len(modes) != 1:
        raise ValueError("Expected a selected native V11 model")
    if args.import_from or args.complete_from:
        starts, finishes = [], []
        for source in args.import_from or args.complete_from:
            source_manifest = source / "configuration.json"
            subset = read(source_manifest)
            verify_fold(config, subset)
            starts.append(source_manifest.stat().st_mtime)
            for row in subset["tile_rows"]:
                receipt = source / f"tile-{row:03d}-check.json"
                if receipt.is_file():
                    adopt(source, production, row, modes)
                    finishes.append(receipt.stat().st_mtime)
                    print(f"imported native tile {row}", flush=True)
        if args.complete_from:
            for row in config["tile_rows"]:
                stem = f"tile-{row:03d}"
                if not ((production / f"{stem}-check.json").is_file()
                        and (production / f"{stem}-{modes[0]}.nc").is_file()):
                    raise ValueError(f"Missing native production tile {row}")
            write_json(production / "run.json", {"configuration": config, "scores": {},
                                                 "elapsed_seconds": max(finishes) - min(starts)})
        return
    rows = [row for row in config["tile_rows"] if args.first <= row <= args.last
            and not (production / f"tile-{row:03d}-check.json").exists()]
    if not rows:
        return
    scratch = args.scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    jobs, subset = checked_inputs(TEST_SCENARIO, scratch, rows)
    subset.update(modes=list(modes), used_latitude_indices=[int(index) for job in jobs for index in job.core.latitude_slots])
    verify_fold(config, subset)
    manifest = scratch / "configuration.json"
    if manifest.is_file() and read(manifest) != subset:
        raise ValueError("The scratch output contains a different subset")
    write_json(manifest, subset)
    maximum = safe_workers(args.workers)
    with ProcessPoolExecutor(max_workers=maximum,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        queue = jobs.copy()
        pending = set()
        complete = 0
        while queue or pending:
            occupied = sum(count for flag, count in args.reserve if not flag.is_file())
            limit = max(1, maximum - occupied)
            while queue and len(pending) < limit:
                pending.add(pool.submit(run_tile, queue.pop(), modes, False))
            finished, pending = wait(pending, timeout=12, return_when=FIRST_COMPLETED)
            for response in finished:
                result = response.result()
                adopt(scratch, production, result["row"], modes)
                complete += 1
                print(f"native shard {complete}/{len(jobs)} {result}", flush=True)


if __name__ == "__main__":
    main()
