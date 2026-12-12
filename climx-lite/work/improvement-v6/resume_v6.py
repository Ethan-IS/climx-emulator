"""Resume the native forecast in bounded process groups from verified tile checkpoints."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import xarray as xr

from assemble_v6 import assemble
from run_v6 import HERE, JOINT, WORK, write_json


def load_checkpoints(folders: list[Path], proof: dict | None) -> tuple[dict, dict[int, Path]]:
    base = json.loads((folders[0] / "configuration.json").read_text())
    group_sizes = {base["index_years"]}
    if proof is not None:
        if (proof["forecast_sources"] != base["sources"] or proof["maximum_absolute_error"] != 0. or
                base["index_years"] not in proof["partition_sizes"]):
            raise ValueError("The partition proof does not verify this forecast")
        group_sizes.update(proof["partition_sizes"])
    completed: dict[int, Path] = {}
    with np.load(folders[0] / "emulator_parameters.npz") as baseline:
        for folder in folders:
            manifest = folder / "configuration.json"
            if not manifest.is_file():
                continue
            config = json.loads(manifest.read_text())
            rows = config["tile_rows"]
            years = config["index_years"]
            if years not in group_sizes or config != {**base, "tile_rows": rows, "index_years": years}:
                raise ValueError(f"Forecast checkpoint uses different settings: {folder}")
            files = sorted(folder.glob(f"tile-*-{JOINT}.nc"))
            if files:
                with np.load(folder / "emulator_parameters.npz") as actual:
                    if set(actual.files) != set(baseline.files):
                        raise ValueError(f"Forecast ensemble parameters are incomplete in {folder}")
                    for field in actual.files:
                        np.testing.assert_array_equal(actual[field], baseline[field])
            for path in files:
                row = int(path.name.split("-")[1])
                if row not in rows:
                    raise ValueError(f"Found an unexpected latitude checkpoint: {path}")
                if row in completed:
                    if not path.samefile(completed[row]):
                        with xr.open_dataset(path) as current, xr.open_dataset(completed[row]) as previous:
                            xr.testing.assert_equal(current, previous)
                else:
                    completed[row] = path
    return base, completed


def fill_segment(files: dict[int, Path], source: Path, output: Path, config: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "configuration.json", {**config, "tile_rows": sorted(files)})
    for file in files.values():
        target = output / file.name
        if target.exists():
            if not target.samefile(file):
                with xr.open_dataset(target) as saved, xr.open_dataset(file) as actual:
                    xr.testing.assert_equal(saved, actual)
        else:
            os.link(file, target)
    shutil.copy2(source / "emulator_parameters.npz", output / "emulator_parameters.npz")


def available_workers(maximum: int) -> int:
    if sys.platform != "darwin":
        return maximum
    vm = subprocess.check_output(["vm_stat"], text=True)
    page = re.search(r"page size of (\d+) bytes", vm)
    wired = re.search(r"Pages wired down:\s+(\d+)\.", vm)
    if not page or not wired:
        return min(maximum, 2)
    installed = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    wired_bytes = int(wired.group(1)) * int(page.group(1))
    gib = 1024 ** 3
    usable = installed - wired_bytes - 7 * gib
    return max(1, min(maximum, usable // (4 * gib)))


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--index-years", type=int)
    cli.add_argument("--partition-proof", type=Path)
    cli.add_argument("--memory-aware", action="store_true")
    cli.add_argument("--reference", type=Path, default=WORK / "improvement-v5/native-final")
    cli.add_argument("--output", type=Path, default=HERE / "native-final")
    args = cli.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        cli.error("Expected positive worker and group counts")
    previous = [HERE / "production-south", HERE / "production-north"]
    workspace = HERE / "resumed-tiles"
    workspace.mkdir(exist_ok=True)
    proof = json.loads(args.partition_proof.read_text()) if args.partition_proof else None
    clocks = json.loads((HERE / "production-start.json").read_text())
    wave = 0
    while True:
        folders = [*previous, *sorted(workspace.glob("wave-*"))]
        base, completed = load_checkpoints(folders, proof)
        requested_group = args.index_years or base["index_years"]
        if requested_group != base["index_years"] and (proof is None or requested_group not in proof["partition_sizes"]):
            raise ValueError("The checkpoint partition size must be shown to be equivalent")
        starts = set(range(0, 192, base["tile_size"]))
        if set(completed) - starts:
            raise ValueError("Forecast checkpoint rows are outside the production grid")
        remaining = sorted(starts - set(completed))
        print(f"{len(completed)}/{len(starts)} completed native tiles", flush=True)
        if not remaining:
            combined = workspace / "combined"
            fill_segment(completed, previous[0], combined, base)
            result = assemble([combined], args.output, clocks["started_epoch"])
            print(f"Forecast completed: {result['file']['sha256']}", flush=True)
            break
        if args.limit is not None and wave >= args.limit:
            break
        workers = available_workers(args.workers) if args.memory_aware else args.workers
        rows = remaining[:workers]
        print(f"Starting {len(rows)} workers with {requested_group}-year index partitions", flush=True)
        folder = workspace / f"wave-{rows[0]:03d}-{rows[-1]:03d}"
        subprocess.run([sys.executable, str(HERE / "run_v6.py"), "--reference", str(args.reference),
                        "--out", str(folder), "--workers", str(len(rows)), "--index-years", str(requested_group),
                        "--rows", *map(str, rows)], check=True)
        wave += 1


if __name__ == "__main__":
    main()
