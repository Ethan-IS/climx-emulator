"""Pool the organizer's native monthly aerosol emissions by AR6 region and season."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import time

import h5py
import numpy as np

from reference_v9 import NATIVE_STAGE
from climx_analog import LAT, LON, RELEASE, TEST_SCENARIO, TRAIN_SCENARIOS, official_file, write_json
from native_inputs import DAYS_IN_MONTH
from prepare_v7 import pool_matrix
from rain_spells import SEASONS, seasons
from run_v8 import digest, read


NATIVE = NATIVE_STAGE.parent
CACHE = NATIVE / "regional-aerosols-v9"
FIELDS = ("BC_AX", "BC_N", "SO4_PR")
TEST_NAME = "NorESM2-MM_r1i1p1f1_with_forcing_test_forcings_ssp245.nc"
TEST_SIZE = 1_376_353_869
TEST_SHA256 = "09d4b2f843175662dad53650b3499304e4d3486142c59e8646db9b5a689b88b1"


def test_source() -> Path:
    file = NATIVE / TEST_NAME
    if not file.is_file():
        pending = file.with_suffix(".nc.v9-download")
        url = f"https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/{RELEASE}/full/{TEST_NAME}?download=true"
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                        "--connect-timeout", "20", "--continue-at", "-", "--output", str(pending), url], check=True)
        verify_test(pending)
        pending.replace(file)
    else:
        verify_test(file)
    return file


def verify_test(path: Path) -> None:
    with path.open("rb") as file:
        if path.stat().st_size != TEST_SIZE or hashlib.file_digest(file, "sha256").hexdigest() != TEST_SHA256:
            raise ValueError("Expected the pinned, organizer-provided SSP2-4.5 native forcings")


def source(case: str) -> Path:
    return test_source() if case == TEST_SCENARIO else official_file(NATIVE, f"train_{case}")


def prepare(case: str) -> tuple[str, float]:
    start = time.monotonic()
    path = source(case)
    expected = {"release": RELEASE, "scenario": case, "source": path.name, "size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns, "fields": list(FIELDS), "seasons": list(SEASONS),
                "years": [2015, 2100], "geography": "AR6 land regions; ocean latitude bands",
                "source_code": digest(Path(__file__))}
    if case == TEST_SCENARIO:
        expected["sha256"] = TEST_SHA256
    folder = CACHE / case
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "configuration.json"
    destination = folder / "seasonal.npy"
    weights = pool_matrix()
    shape = (86, 4, weights.shape[0], len(FIELDS))
    if manifest.is_file():
        if read(manifest) != expected:
            raise ValueError(f"Aerosol input changed for {case}; use a fresh feature cache")
        existing = np.load(destination, allow_pickle=False)
        if existing.shape != shape or existing.dtype != np.float32 or not np.isfinite(existing).all():
            raise ValueError(f"Invalid regional aerosol cache for {case}")
        return case, 0.
    monthly = np.empty((86 * 12, weights.shape[0], len(FIELDS)), dtype=np.float64)
    dsizes = (1, 86 * 12, len(LAT), len(LON))
    month_steps = np.tile(DAYS_IN_MONTH, 86)
    with h5py.File(path, rdcc_nbytes=32 * 1024**2) as data:
        np.testing.assert_allclose(data["lat"][:], LAT, atol=1e-5, rtol=0.)
        np.testing.assert_allclose(data["lon"][:], LON, atol=1e-5, rtol=0.)
        time_axis = data["time_month"]
        np.testing.assert_array_equal(np.diff(time_axis[:]), month_steps[:-1])
        if time_axis.attrs["calendar"] != b"noleap" or b"since 2015-01-" not in time_axis.attrs["units"]:
            raise ValueError("Unexpected calendar for the official monthly aerosol forcings")
        for column, name in enumerate(FIELDS):
            emissions = data[name]
            if emissions.shape != dsizes or emissions.attrs["units"] != b"molecules cm-2 s-1":
                raise ValueError(f"Unexpected native layout for {name}")
            for first in range(0, len(month_steps), 12):
                block = emissions[0, first:first + 12]
                if not np.isfinite(block).all() or np.any(block < 0.):
                    raise ValueError(f"Invalid aerosol value in {case} {name} at offset {first}")
                monthly[first:first + len(block), :, column] = (weights @ block.reshape(len(block), -1).T).T
    monthly = monthly.reshape(86, 12, weights.shape[0], len(FIELDS))
    month_groups = seasons(np.arange(12))
    features = np.empty(shape, dtype=np.float32)
    for group in range(4):
        subset = month_groups == group
        features[:, group] = np.average(monthly[:, subset], axis=1, weights=DAYS_IN_MONTH[subset])
    pending = destination.with_suffix(".pending.npy")
    np.save(pending, features, allow_pickle=False)
    pending.replace(destination)
    write_json(manifest, expected)
    return case, time.monotonic() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.cases)) != len(args.cases):
        parser.error("Use distinct scenarios and a positive worker count")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for case, seconds in pool.map(prepare, args.cases or (*TRAIN_SCENARIOS, TEST_SCENARIO)):
            print(f"{case} native regional aerosol forcings ready in {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
