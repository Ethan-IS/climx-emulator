"""Package the full native V11 forecast and prove the Kaggle row layout."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import xarray as xr

from regional_temperature import MODES
from run_v11 import CLIMX_INDEX_COLUMNS, RAIN, TEST_SCENARIO, TRAIN_SCENARIOS, read, write_json
from run_v7 import LAT, LON, files_to_dataset, verify_parquet, write_kaggle_submission_parquet
from package_v8 import verify_audit_rows

BASENAME = "submission_climx_native_v11.parquet"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def paired_file_comparison(candidate, reference):
    new, old = pq.ParquetFile(candidate), pq.ParquetFile(reference)
    if new.schema_arrow.remove_metadata() != old.schema_arrow.remove_metadata():
        raise ValueError("The submission schema differs from the V10 schema")
    changes = dict.fromkeys(CLIMX_INDEX_COLUMNS, 0)
    assert new.metadata.num_rows == old.metadata.num_rows
    for a, b in zip(new.iter_batches(batch_size=131_072), old.iter_batches(batch_size=131_072), strict=True):
        ids = a.column(0).to_numpy()
        np.testing.assert_array_equal(ids, b.column(0).to_numpy())
        for col, name in enumerate(CLIMX_INDEX_COLUMNS, 1):
            difference = a.column(col).to_numpy() != b.column(col).to_numpy()
            if (name in RAIN and difference.any()) or np.any(difference & (ids < len(LAT) * len(LON))):
                raise ValueError(f"Unexpected change to the preserved first-year or precipitation weather in {name}")
            changes[name] += int(np.count_nonzero(difference))
    if not all(changes[name] > 0 for name in ("TR", "FD", "TNn")):
        raise ValueError("Some of the requested temperature indices did not change")
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--v10", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assessment = read(args.validation)
    selected = assessment["selected"]
    if selected not in MODES or set(assessment["folds"]) != set(TRAIN_SCENARIOS):
        raise ValueError("The packaged method must have a complete set of paired holdouts")
    old = read(args.v10.parent / "V10-file-verification.json")
    if digest(args.v10) != old["sha256"]:
        raise ValueError("The V10 submission no longer matches its receipt")
    forecast_run = read(args.forecast / "run.json")
    settings = forecast_run["configuration"]
    starts = list(range(0, len(LAT), settings["tile_size"]))
    expected = (settings["target"] == TEST_SCENARIO and settings["train"] == list(TRAIN_SCENARIOS)
                and settings["modes"] == [selected] and settings["tile_rows"] == starts
                and settings["used_latitude_indices"] == list(range(len(LAT)))
                and settings["longitude_indices"] == list(range(len(LON))))
    if not expected or TEST_SCENARIO in settings["calibration_sources"]:
        raise ValueError("Incomplete or invalid full-resolution inference")
    audit = read(args.audit / "run.json")["configuration"]
    common = ("target", "train", "members", "batch", "tile_size", "index_years", "calibration_sources",
              "control_run_sha256", "sources", "latitude_indices", "longitude_indices")
    if (audit["methods"] != [selected] or audit["index_years_used"] == settings["index_years"]
            or any(audit["settings"][key] != settings[key] for key in common)):
        raise ValueError("The independent replay is not for the selected model")
    row = audit["row"]
    name = f"tile-{row:03d}-{selected}.nc"
    with xr.open_dataset(args.audit / name) as verified, xr.open_dataset(args.forecast / name) as expected_tile:
        xr.testing.assert_equal(verified, expected_tile)
        reproduced = verified.load()
    assembled = files_to_dataset(args.forecast, selected, len(starts))[list(CLIMX_INDEX_COLUMNS)]
    if dict(assembled.sizes) != {"time": 86, "lat": len(LAT), "lon": len(LON)}:
        raise ValueError("Unexpected dimensions in the native forecast")
    np.testing.assert_allclose(assembled.lat.values, LAT, atol=1.e-5, rtol=0.)
    np.testing.assert_allclose(assembled.lon.values, LON, atol=1.e-5, rtol=0.)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / BASENAME
    pending = path.with_suffix(".part.parquet")
    write_kaggle_submission_parquet(assembled, pending, compression="zstd")
    receipt = verify_parquet(pending)
    changed = paired_file_comparison(pending, args.v10)
    matched = verify_audit_rows(pending, reproduced, row)
    receipt.update(filename=BASENAME, candidate=selected, members=settings["members"],
                   independently_replayed_rows=matched, changed_rows_from_v10=changed,
                   v10_sha256=old["sha256"], validation_sha256=digest(args.validation),
                   sources=settings["sources"], forecast_elapsed_seconds=forecast_run["elapsed_seconds"])
    pending.replace(path)
    write_json(args.out / "V11-file-verification.json", receipt)
    print(f"{path}: {receipt['rows']:,} rows, {matched:,} independently reproduced rows, SHA-256 {receipt['sha256']}")


if __name__ == "__main__":
    main()
