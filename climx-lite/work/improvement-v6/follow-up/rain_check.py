"""Replay V6 precipitation and compare two daily rainfall calibrations."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import xarray as xr


HERE = Path(__file__).resolve().parent
V6 = HERE.parent
WORK = V6.parent
sys.path.insert(0, str(V6))

from run_v6 import INDICES_BY_FIELD, JOINT, write_json


CASES = ("ssp126", "ssp370")
VARIANTS = ("storm-excess", "persistence+storm-excess", "persistence+wet-intensity")
RAIN = list(INDICES_BY_FIELD["pr"])


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def run(case: str, workers: int) -> None:
    source = V6 / f"extended-{case}"
    reference = HERE / f"reference-{case}"
    output = HERE / case
    reference.mkdir(exist_ok=True)
    config = read(source / "configuration.json")
    if config["target"] != case or case in {*config["train"], *config["forcing_only_training"]}:
        raise ValueError("The held-out scenario must be absent from the training cases")
    # Adapt the V6 record to the interface of the existing daily-weather experiment runner.
    write_json(reference / "configuration.json", {
        **config, "comparison": {"joint": config["baseline_calibration"]},
        "monthly_projection": not config["daily_projection"],
    })
    sources = {"emulator_parameters.npz": "emulator_parameters.npz"}
    sources.update({f"tile-{row:03d}-joint.nc": f"tile-{row:03d}-{JOINT}.nc" for row in config["tile_rows"]})
    for name, filename in sources.items():
        path = reference / name
        original = source / filename
        if path.is_symlink():
            if path.resolve() != original:
                raise ValueError(f"Unexpected reference at {path}")
        else:
            path.symlink_to(original)
    subprocess.run([sys.executable, str(WORK / "improvement-v5/run_v5.py"), "--reference", str(reference),
                    "--out", str(output), "--workers", str(workers), "--index-years", "20",
                    "--variants", *VARIANTS], cwd=WORK, check=True)


def verify(case: str) -> dict:
    source = V6 / f"extended-{case}"
    output = HERE / case
    config = read(source / "configuration.json")
    for row in config["tile_rows"]:
        stem = f"tile-{row:03d}"
        with xr.open_dataset(source / f"{stem}-{JOINT}.nc") as saved:
            with xr.open_dataset(output / f"{stem}-{VARIANTS[0]}.nc") as replay:
                xr.testing.assert_equal(replay[RAIN], saved[RAIN])
    record = read(output / "run.json")
    scores = {name: record["scores"][name]["indices"] for name in VARIANTS}
    original = read(source / "run.json")["scores"][JOINT]["indices"]
    np.testing.assert_allclose(list(original.values()), [scores[VARIANTS[0]][key] for key in original],
                               rtol=0., atol=1e-12)
    return {"land_cells": record["sample_land_cells"], "land_regions": record["sample_land_regions"],
            "replayed_native_tiles": len(config["tile_rows"]), "scores": {"v6": original, **scores}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers-per-scenario", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    if not args.verify_only:
        with ThreadPoolExecutor(max_workers=len(CASES)) as pool:
            jobs = [pool.submit(run, case, args.workers_per_scenario) for case in CASES]
            for job in jobs:
                job.result()
    # Keep NetCDF reads on one thread because its Python backend is not thread-safe.
    cases = {case: verify(case) for case in CASES}
    averages = {
        name: {key: float(np.mean([case["scores"][name][key] for case in cases.values()]))
               for key in next(iter(cases.values()))["scores"][name]}
        for name in ("v6", *VARIANTS)
    }
    write_json(HERE / "paired-rain-check.json", {"holdouts": cases, "averages": averages,
                                               "elapsed_seconds": time.monotonic() - start,
                                               "completed_forecast_reused": args.verify_only})


if __name__ == "__main__":
    main()
