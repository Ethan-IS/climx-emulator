"""Assemble disjoint native latitude segments from the same V6 weather model."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import xarray as xr

from run_v6 import JOINT, TEST_SCENARIO, TRAIN_SCENARIOS, write_checked_projection, write_json


def assemble(segments: list[Path], output: Path, start: float) -> dict:
    manifests = [json.loads((segment / "configuration.json").read_text()) for segment in segments]
    base = manifests[0]
    legal_rows = list(range(0, 192, base["tile_size"]))
    if (base["target"] != TEST_SCENARIO or base["train"] != list(TRAIN_SCENARIOS) or
            base["variants"] != [JOINT] or not base["full_indices"] or base["smoke"]):
        raise ValueError("Expected the complete three-scenario native V6 weather configuration")
    source = {}
    for segment, record in zip(segments, manifests, strict=True):
        rows = record["tile_rows"]
        if record != {**base, "tile_rows": rows} or set(rows).intersection(source):
            raise ValueError("Segments overlap or were generated with different settings")
        for first in rows:
            path = segment / f"tile-{first:03d}-{JOINT}.nc"
            if not path.is_file():
                raise FileNotFoundError(path)
            source[first] = path
        with np.load(segments[0] / "emulator_parameters.npz") as original, np.load(segment / "emulator_parameters.npz") as actual:
            if set(original.files) != set(actual.files):
                raise ValueError("The saved ensemble parameters differ")
            for name in original.files:
                np.testing.assert_array_equal(original[name], actual[name])
    if sorted(source) != legal_rows:
        raise ValueError(f"Missing or unexpected latitude rows: {set(source).symmetric_difference(legal_rows)}")
    output.mkdir(parents=True, exist_ok=True)
    configuration = {**base, "tile_rows": legal_rows}
    manifest = output / "configuration.json"
    if manifest.exists() and json.loads(manifest.read_text()) != configuration:
        raise ValueError("The destination already holds a different forecast")
    write_json(manifest, configuration)
    for tile in source.values():
        final = output / tile.name
        try:
            os.link(tile, final)
        except FileExistsError:
            if tile.samefile(final):
                continue
            with xr.open_dataset(tile) as original, xr.open_dataset(final) as saved:
                xr.testing.assert_equal(saved, original)
    shutil.copy2(segments[0] / "emulator_parameters.npz", output / "emulator_parameters.npz")
    file = write_checked_projection(output, len(legal_rows))
    result = {"file": file, "configuration": configuration, "elapsed_seconds": time.time() - start,
              "segment_tile_counts": [len(record["tile_rows"]) for record in manifests]}
    pending = output / "run-pending.json"
    write_json(pending, result)
    pending.replace(output / "run.json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", required=True, nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--started-at", required=True, type=Path)
    args = parser.parse_args()
    start = json.loads(args.started_at.read_text())["started_epoch"]
    result = assemble(args.segments, args.out, start)
    print(json.dumps(result["file"], indent=2), flush=True)


if __name__ == "__main__":
    main()
