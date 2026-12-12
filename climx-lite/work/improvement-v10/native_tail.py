"""Compute the final production tiles separately while the primary workers process earlier rows."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing
from pathlib import Path

from run_native_v10 import INITIAL, REGIONAL, TEST_SCENARIO, INPUT, band_gate, fit_region_gate, matched_jobs, read, run_tile
from run_temperature import safe_workers


def link_new(source, destination):
    try:
        destination.hardlink_to(source)
    except FileExistsError:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--first", type=int, default=158)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    production = args.production.resolve()
    config = read(production / "configuration.json")
    modes = tuple(config["modes"])
    if modes != (INITIAL, REGIONAL) or config["slow_independent_daily_replay"]:
        raise ValueError("The fast native production job must have both initial-state candidates")
    rows = [row for row in config["tile_rows"] if row >= args.first and not (production / f"tile-{row:03d}-check.json").exists()]
    if not rows:
        return
    args.scratch.mkdir(parents=True, exist_ok=True)
    scratch = args.scratch.resolve()
    jobs, expected = matched_jobs(TEST_SCENARIO, scratch, rows=rows)
    for key in ("target", "train", "members", "batch", "index_years", "latitude_indices", "longitude_indices"):
        if config[key] != expected[key]:
            raise ValueError(f"Changed production settings for {key}")
    tile = jobs[0].core
    gates = {INITIAL: band_gate(tile), REGIONAL: fit_region_gate(tile.training, INPUT)}
    for mode, value in gates.items():
        if hashlib.sha256(value.tobytes()).hexdigest() != config["gate_sha256"][mode]:
            raise ValueError("Native tail workers used a different trained gate")
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        active = [pool.submit(run_tile, job, modes, gates, job.core.first_row == 190, False) for job in reversed(jobs)]
        for number, answer in enumerate(as_completed(active), 1):
            item = answer.result()
            stem = f"tile-{item['row']:03d}"
            for leaf in [*(f"{stem}-{name}.nc" for name in modes), f"{stem}-check.json"]:
                link_new(scratch / leaf, production / leaf)
            print(f"native tail {number}/{len(jobs)} {item}", flush=True)


if __name__ == "__main__":
    main()
