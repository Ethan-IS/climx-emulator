"""Package and check a validated 192 × 288 ClimX V10 daily-emulator run."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import xarray as xr

from run_temperature import CLIMX_INDEX_COLUMNS, HERE, LAT, LON, TEST_SCENARIO, TRAIN_SCENARIOS, read, write_json
from compare_v10 import INITIAL, REGIONAL, BALANCED
from run_v7 import files_to_dataset, verify_parquet, write_kaggle_submission_parquet
from package_v8 import verify_audit_rows

BASENAME = "submission_climx_native_v10.parquet"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def compare(new, baseline, start_only):
    updated, previous = pq.ParquetFile(new), pq.ParquetFile(baseline)
    if updated.schema_arrow.remove_metadata() != previous.schema_arrow.remove_metadata():
        raise ValueError("The V10 schema does not match the verified V8 submission schema")
    changed = dict.fromkeys(CLIMX_INDEX_COLUMNS, 0)
    first_year = len(LAT) * len(LON)
    for found, old in zip(updated.iter_batches(batch_size=131_072),
                          previous.iter_batches(batch_size=131_072), strict=True):
        ids = found.column(0).to_numpy()
        np.testing.assert_array_equal(ids, old.column(0).to_numpy())
        for column, name in enumerate(CLIMX_INDEX_COLUMNS, 1):
            difference = found.column(column).to_numpy() != old.column(column).to_numpy()
            if start_only and np.any(difference & (ids >= first_year)):
                raise ValueError("Initial-state V10 changed weather-derived indices after the first projected year")
            changed[name] += int(np.sum(difference))
    if not any(changed.values()):
        raise ValueError("The candidate's predictions are identical to the baseline")
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--v8", type=Path, required=True)
    parser.add_argument("--audit-row", type=int, default=74)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    validation = read(args.validation)
    model = validation["method"]
    if model not in (INITIAL, REGIONAL, BALANCED) or set(validation["folds"]) != set(TRAIN_SCENARIOS):
        raise ValueError("Package only a candidate scored on all three omitted scenarios")
    if validation["positive_folds"] == 0 or validation["all_delta"] <= 0.:
        raise ValueError("The submitted candidate should improve the paired native baseline")
    expected = read(args.v8.parent / "V8-file-verification.json")
    if digest(args.v8) != expected["sha256"]:
        raise ValueError("The V8 Parquet changed")
    config = read(args.forecast / "run.json")["configuration"]
    rows = list(range(0, len(LAT), config["tile_size"]))
    if (config["target"] != TEST_SCENARIO or config["train"] != list(TRAIN_SCENARIOS)
            or model not in config["modes"] or config["tile_rows"] != rows
            or config["used_latitude_indices"] != list(range(len(LAT)))
            or config["longitude_indices"] != list(range(len(LON)))):
        raise ValueError("Incomplete or mismatched SSP2-4.5 model")
    audit = read(args.audit / "run.json")["configuration"]
    for key in ("train", "target", "members", "batch", "tile_size", "index_years", "latitude_indices",
                "longitude_indices", "fitted_gmst_from", "donor_sources"):
        if audit[key] != config[key]:
            raise ValueError(f"Different settings in the replay for {key}")
    if model not in audit["modes"]:
        raise ValueError("The selected mode is missing from the replay")
    if model in (INITIAL, REGIONAL) and (audit["gate_sha256"][model] != config["gate_sha256"][model]
                                        or not audit["slow_independent_daily_replay"]):
        raise ValueError("The initialization must use the same parameters and independent full-horizon baseline")
    if model == BALANCED and audit["weather_selection"] != config["weather_selection"]:
        raise ValueError("The balanced donor membership changed during replay")
    audited_row = args.audit_row
    audit_path = args.audit / f"tile-{audited_row:03d}-{model}.nc"
    projected_row = args.forecast / f"tile-{audited_row:03d}-{model}.nc"
    with xr.open_dataset(audit_path) as source, xr.open_dataset(projected_row) as state:
        xr.testing.assert_equal(source[list(CLIMX_INDEX_COLUMNS)].transpose("time", "lat", "lon"),
                                state[list(CLIMX_INDEX_COLUMNS)].transpose("time", "lat", "lon"))
        reproduced = source.load()
    whole = files_to_dataset(args.forecast, model, len(rows))[list(CLIMX_INDEX_COLUMNS)]
    if dict(whole.sizes) != {"time": 86, "lat": len(LAT), "lon": len(LON)}:
        raise ValueError("The projection is missing years or locations")
    np.testing.assert_allclose(whole.lat.values, LAT, rtol=0., atol=1.e-5)
    np.testing.assert_allclose(whole.lon.values, LON, rtol=0., atol=1.e-5)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / BASENAME
    pending = path.with_suffix(".pending.parquet")
    write_kaggle_submission_parquet(whole, pending, compression="zstd")
    result = verify_parquet(pending)
    changed = compare(pending, args.v8, start_only=model in (INITIAL, REGIONAL))
    audited = verify_audit_rows(pending, reproduced, audited_row)
    result.update(filename=BASENAME, members=config["members"], candidate=model, changed_rows_from_v8=changed,
                  prior_v8_sha256=expected["sha256"], validation_sha256=digest(args.validation),
                  exact_independent_parquet_rows=audited, elapsed_native_seconds=read(args.forecast / "run.json")["elapsed_seconds"],
                  sources=config["new_sources"])
    pending.replace(path)
    write_json(args.out / "V10-file-verification.json", result)
    print(f"{path}: {result['rows']:,} rows, {audited:,} independently reproduced rows, SHA-256 {result['sha256']}")


if __name__ == "__main__":
    main()
