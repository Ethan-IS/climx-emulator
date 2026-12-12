"""Verify and stage the additional native weather for ClimX V6."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from run_v6 import ADDED_SCENARIO, HERE, NATIVE, NATIVE_STAGE, RELEASE, WORK, write_json
from climx_analog import VARIABLES
from download_native import metadata
from prepare_thresholds import cache_dir as v4_cache
from temperature_events import EVENTS, location as event_source
from weather_moments import FIELDS as V5_FIELDS, feature_cache as v5_cache


def verify_source() -> dict:
    entry = metadata((f"train_{ADDED_SCENARIO}",))[0]
    source = NATIVE / Path(entry["path"]).name
    stat = source.stat()
    if stat.st_size != entry["size"]:
        raise ValueError(f"The official SSP5-8.5 file must have {entry['size']:,} bytes")
    expected = {"release": RELEASE, "official_file": entry["path"], "size": entry["size"],
                "sha256": entry["lfs"]["oid"], "source_mtime_ns": stat.st_mtime_ns}
    receipt = HERE / "ssp585-source-verification.json"
    if receipt.is_file() and json.loads(receipt.read_text()) == expected:
        return expected
    with source.open("rb") as raw:
        digest = hashlib.file_digest(raw, "sha256").hexdigest()
    if digest != expected["sha256"]:
        raise ValueError(f"SSP5-8.5 SHA-256 differs from the publisher: {digest}")
    write_json(receipt, expected)
    print(f"Publisher SHA-256 verified for {entry['size']:,} bytes: {digest}", flush=True)
    return expected


def run(command: tuple[str, ...]) -> None:
    subprocess.run([sys.executable, *command], cwd=WORK, check=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--skip-latitude-cache", action="store_true")
    args = cli.parse_args()
    started = time.perf_counter()
    receipt = verify_source()
    scenario = ADDED_SCENARIO
    builds = (
        ("improvement-v3/prepare_v3.py", "native", scenario, "--workers", "3"),
        ("improvement-v4/prepare_thresholds.py", "native", scenario, "--workers", "2"),
        ("improvement-v5/prepare_v5.py", "native", scenario, "--workers", "2"),
        ("improvement-next/temperature_events.py", "native", scenario, "--workers", "2"),
    )
    with ThreadPoolExecutor(max_workers=len(builds)) as pool:
        for _ in pool.map(run, builds):
            pass
    if not args.skip_latitude_cache:
        run(("improvement-v3/tile_cache.py", scenario, "--workers", "2"))

    staged = NATIVE_STAGE / scenario
    files = [staged / f"{name}_{kind}.npy" for name in VARIABLES for kind in ("analog", "monthly")]
    if not args.skip_latitude_cache:
        files.extend(staged / f"{name}_analog-by-latitude.npy" for name in VARIABLES)
    files.extend(v4_cache(NATIVE_STAGE) / scenario / f"{field}_counts.npy" for field in EVENTS)
    files.extend(v5_cache(NATIVE_STAGE) / scenario / f"{field}.npy" for field in V5_FIELDS)
    files.extend(event_source(NATIVE_STAGE, scenario, field) for field in EVENTS)
    inventory = {}
    for path in files:
        data = np.load(path, mmap_mode="r")
        inventory[str(path.relative_to(WORK))] = {
            "dtype": str(data.dtype), "shape": list(data.shape), "bytes": path.stat().st_size,
        }
    write_json(HERE / "ssp585-stage.json", {"source": receipt, "files": inventory,
                                          "elapsed_seconds": time.perf_counter() - started})
    print(f"SSP5-8.5 staged with {len(inventory)} arrays", flush=True)


if __name__ == "__main__":
    main()
