"""Verify the delivered model and package code and evidence without ClimX source data."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow.parquet as pq
import xarray as xr

from native_inputs import WORK
from climx_analog import CLIMX_INDEX_COLUMNS, RELEASE, write_json
from verify_parquet import check

UPSTREAM_COMMIT = "142de0941414cf4b113dd44d2187b46aa53b5ae2"
DELIVERED_NAME = "submission_climx_native_v2.parquet"
POINTS = ((0, 0, 0), (0, 0, 287), (0, 191, 0), (0, 191, 287), (17, 48, 175),
          (28, 36, 120), (41, 82, 250), (48, 109, 131), (67, 135, 22),
          (85, 0, 0), (85, 0, 287), (85, 191, 0), (85, 191, 287))


def verify_coordinates(path: Path, run: Path, variant: str, tile_size: int) -> int:
    points = {(t * 192 + lat) * 288 + lon: (t, lat, lon) for t, lat, lon in POINTS}
    read = {}
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=131072):
        stop = offset + batch.num_rows
        for row in points:
            if offset <= row < stop:
                read[row] = [batch.column(col)[row - offset].as_py() for col in range(1, batch.num_columns)]
        offset = stop
    for index, (t, lat, lon) in points.items():
        first = lat // tile_size * tile_size
        with xr.open_dataset(run / f"tile-{first:03d}-{variant}.nc") as tile:
            selected = tile.isel(time=t, lat=lat - first, lon=lon)
            expected = [selected[name].item() for name in CLIMX_INDEX_COLUMNS]
        np.testing.assert_array_equal(read[index], expected)
    return len(points)


def instructions(config: dict, requirements: str, archive: ZipFile) -> None:
    training = config["training"]
    name = config["variants"][0]
    lite_training = config.get("lite_forcing_training", [])
    forcing_args = f"--lite-forcing-training {' '.join(lite_training)} " if lite_training else ""
    commands = [
        "uv venv --python 3.11 .venv",
        "uv pip install --python .venv/bin/python -r requirements.txt",
        ".venv/bin/python download_lite.py",
        ".venv/bin/python improvement/download_native.py" + (" --with-validation" if "ssp370" in training else ""),
        ".venv/bin/python improvement-v2/native_inputs.py historical",
    ]
    for scenario in training:
        if scenario != "ssp370":
            commands.append(f".venv/bin/python improvement-v2/fetch_public_native.py {scenario}")
        commands.append(f".venv/bin/python improvement-v2/native_inputs.py {scenario}")
    commands += [
        "VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 "
        ".venv/bin/python improvement-v2/future_runner.py ssp245 "
        f"--native-training {' '.join(training)} {forcing_args}--variants {name} "
        f"--ensemble {config['ensemble']} --tile {config['latitude_rows_per_tile']} "
        f"--batch {config['batch_size']} --workers 4 --out run/native-v2",
        f".venv/bin/python improvement/verify_parquet.py run/native-v2/{DELIVERED_NAME} --out run/verification.json",
    ]
    readme = f"""# ClimX native daily weather emulator

This package reproduces the accompanying SSP2-4.5 Parquet. It uses official ClimX data revision `{RELEASE}`
and official index and evaluation code at `{UPSTREAM_COMMIT}`.

The emulator predicts seven daily native fields for each realization. The main-track file contains
the unweighted average of the official climate indices across realizations. The forcing coefficients,
donor assignments and benchmark scores are in the evidence folder. Native spatial response fields
are recomputed from the pinned inputs inside each inference tile. The downloaded input files are required locally.

Run each command from the extracted directory. The public full-resolution training files take tens of
gigabytes each; monthly moments, historical reference thresholds and analogs are staged on disk.

```sh
{chr(10).join(commands)}
```

[Competition and rules](https://ipl-uv.github.io/ClimX/) ·
[Data revision](https://huggingface.co/datasets/isp-uv-es/ClimX/tree/{RELEASE})
"""
    archive.writestr("ClimX-v2/README.md", readme)
    archive.writestr("ClimX-v2/requirements.txt", requirements)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("delivery", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--evidence", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    raw = json.loads((args.run / "run.json").read_text())
    config = raw["configuration"]
    source = args.run / DELIVERED_NAME
    args.delivery.mkdir(parents=True, exist_ok=True)
    result = args.delivery / DELIVERED_NAME
    shutil.copy2(source, result)
    verification = check(result)
    assert verification["sha256"] == raw["verification"]["sha256"]
    verification["verified_coordinate_points"] = verify_coordinates(
        result, args.run, config["variants"][0], config["latitude_rows_per_tile"],
    )
    verification["dataset_revision"] = RELEASE
    verification["official_code_revision"] = UPSTREAM_COMMIT
    verification["run_seconds"] = raw["elapsed_seconds"]
    write_json(args.delivery / "파일-검증.json", verification)
    shutil.copy2(args.report, args.delivery / args.report.name)
    shutil.copy2(args.report, args.delivery / "ClimX-v2-분석.md")

    upstream = WORK / "improvement/reproduction/upstream"
    requirements = (WORK / "improvement/reproduction/requirements.txt").read_text()
    extra = next(line for line in (WORK / "environment-resolved.txt").read_text().splitlines()
                 if line.startswith("h5netcdf=="))
    package = args.delivery / "ClimX-v2-재현.zip"
    old_files = ("annual_partitions.py", "climx_analog.py", "climx_native.py", "download_native.py", "verify_parquet.py")
    new_files = ("future_model.py", "future_runner.py", "native_inputs.py", "fetch_public_native.py", "verify_pipeline.py")
    with ZipFile(package, "w", ZIP_DEFLATED) as archive:
        instructions(config, requirements.rstrip() + "\n" + extra + "\n", archive)
        lite = (WORK / "download_lite.py").read_text().replace('revision = curl_json(api)["sha"]', f'revision = "{RELEASE}"')
        archive.writestr("ClimX-v2/download_lite.py", lite)
        for folder, chosen in (("improvement", old_files), ("improvement-v2", new_files)):
            for filename in chosen:
                archive.write(WORK / folder / filename, f"ClimX-v2/{folder}/{filename}")
        for item in sorted(upstream.rglob("*")):
            if item.is_file() and "__pycache__" not in item.parts:
                archive.write(item, Path("ClimX-v2/upstream") / item.relative_to(upstream))
        for evidence in (args.run / "daily_emulator_parameters.npz", args.run / "run.json",
                         args.delivery / "파일-검증.json", args.report):
            archive.write(evidence, f"ClimX-v2/evidence/{evidence.name}")
        for evidence in args.evidence:
            archive.write(evidence, f"ClimX-v2/evidence/{evidence.parent.name}-{evidence.name}")
    with ZipFile(package, "r") as archive:
        if archive.testzip() is not None:
            raise OSError(f"Could not read the reproducibility archive {package}")
        assert not any(file.endswith(".nc") for file in archive.namelist())
    print(f"{verification['rows']:,} rows; {verification['bytes']:,} bytes; SHA-256 {verification['sha256']}")
    print(f"{verification['verified_coordinate_points']} exact coordinate checks; verified archive {package.name}")


if __name__ == "__main__":
    main()
