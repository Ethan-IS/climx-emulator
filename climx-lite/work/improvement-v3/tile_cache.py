"""Store official analog arrays in latitude order for native inference."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from prepare_v3 import NATIVE_STAGE, TRAIN_SCENARIOS, VARIABLES


def tile_layout(source: Path) -> Path:
    output = source.with_name(source.name.replace("_analog.npy", "_analog-by-latitude.npy"))
    if output.is_file():
        return output
    raw = np.load(source, mmap_mode="r")
    donors, days, lats, lons = raw.shape
    pending = output.with_suffix(f".{os.getpid()}.tmp.npy")
    indexed = np.lib.format.open_memmap(pending, mode="w+", dtype=raw.dtype, shape=(lats, donors, days, lons))
    for donor in range(donors):
        indexed[:, donor] = raw[donor].transpose(1, 0, 2)
    indexed.flush()
    for donor, latitude in ((0, 0), (donors // 2, lats // 2), (donors - 1, lats - 1)):
        np.testing.assert_array_equal(indexed[latitude, donor], raw[donor, :, latitude])
    del indexed
    pending.replace(output)
    return output


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", nargs="+", choices=TRAIN_SCENARIOS)
    parser.add_argument("--fields", nargs="+", choices=VARIABLES, default=VARIABLES)
    parser.add_argument("--workers", type=int, default=2)
    args=parser.parse_args()
    paths=[NATIVE_STAGE/case/f"{name}_analog.npy" for case in args.scenarios for name in args.fields]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for output in pool.map(tile_layout, paths):
            print(output.name, flush=True)


if __name__=="__main__":
    main()
