"""Assemble and verify the selected V12 native submission."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import xarray as xr

from run_v12 import (
    CLIMX_INDEX_COLUMNS, MODES, RAIN, TEST_SCENARIO, TRAIN_SCENARIOS, V11, control, digest,
    read, write_record,
)
from run_v7 import LAT, LON, files_to_dataset, verify_parquet, write_kaggle_submission_parquet
from package_v8 import verify_audit_rows

BASENAME = "submission_climx_native_v12.parquet"


def compare_files(candidate, baseline):
    new, old = pq.ParquetFile(candidate), pq.ParquetFile(baseline)
    if (new.schema_arrow.remove_metadata() != old.schema_arrow.remove_metadata()
            or new.metadata.num_rows != old.metadata.num_rows):
        raise ValueError("Unexpected full-resolution submission schema or row count")
    changed = dict.fromkeys(CLIMX_INDEX_COLUMNS, 0)
    samples = zip(new.iter_batches(batch_size=131_072), old.iter_batches(batch_size=131_072), strict=True)
    for prediction, previous in samples:
        ids = prediction.column(0).to_numpy()
        np.testing.assert_array_equal(ids, previous.column(0).to_numpy())
        for column, name in enumerate(CLIMX_INDEX_COLUMNS, 1):
            moved = prediction.column(column).to_numpy() != previous.column(column).to_numpy()
            if (name not in RAIN and np.any(moved)) or np.any(moved & (ids < len(LAT) * len(LON))):
                raise ValueError(f"Unexpected change to commonly computed {name} weather")
            changed[name] += int(moved.sum())
    if any(changed[name] == 0 for name in RAIN):
        raise ValueError("The V12 model must contribute to all six rainfall outputs")
    return changed


def checked_runs(args):
    old = read(args.v11.parent / "V11-file-verification.json")
    if digest(args.v11) != old["sha256"]:
        raise ValueError("The V11 baseline Parquet differs from its receipt")
    verified = read(args.validation)
    selected = verified["selected"]
    if selected not in MODES or set(verified["scores"]) != set(TRAIN_SCENARIOS):
        raise ValueError("The selected forecast needs all three held-out scenarios")
    native = read(args.native / "run.json")
    audit = read(args.audit / "run.json")["configuration"]
    settings = native["configuration"]
    target_shape = (settings["target"], settings["train"], settings["modes"], settings["members"])
    if target_shape != (TEST_SCENARIO, list(TRAIN_SCENARIOS), [selected], 64):
        raise ValueError("Unexpected scenario, ensemble or V12 candidate")
    rows = list(range(0, len(LAT), settings["tile_size"]))
    if (settings["tile_rows"] != rows or settings["used_latitude_indices"] != list(range(len(LAT)))
            or settings["longitude_indices"] != list(range(len(LON)))):
        raise ValueError("The V12 artifact needs every native grid cell")
    against = ("target", "train", "members", "batch", "index_years", "rain_sources", "rain_archives", "v11_control")
    if (any(audit[key] != settings[key] for key in against)
            or audit["index_years_used"] == settings["index_years_used"] or selected not in audit["modes"]
            or len(audit["tile_rows"]) != 1 or audit["tile_rows"][0] not in rows):
        raise ValueError("The audit must independently replay the same native model")
    for case, pair in verified["scores"].items():
        validation = verified["configuration"][case]
        if (case in validation["train"] or validation["members"] != 48 or validation["rain_sources"] != settings["rain_sources"]
                or selected not in pair):
            raise ValueError(f"{case} has a different held-out validation setup")
    return old, settings, native["elapsed_seconds"], audit, selected, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--v11", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    old, settings, elapsed, audit, name, rows = checked_runs(args)
    row = audit["tile_rows"][0]
    stem = f"tile-{row:03d}"
    receipt = read(args.audit / f"{stem}-check.json")
    if not receipt["exact_rain_replay"] or receipt["index_years_used"] != audit["index_years_used"]:
        raise ValueError("The native audit has not proved the original daily rainfall replay")
    with xr.open_dataset(args.audit / f"{stem}-{name}.nc") as replay, +            xr.open_dataset(args.native / f"{stem}-{name}.nc") as predicted, +            xr.open_dataset(control(TEST_SCENARIO) / f"{stem}-{V11}.nc") as baseline:
        xr.testing.assert_equal(replay, predicted)
        verified_tile = xr.merge([baseline.drop_vars(list(RAIN)), replay], join="exact")[list(CLIMX_INDEX_COLUMNS)].load()

    seasonal_rain = files_to_dataset(args.native, name, len(rows))
    v11_temperature = files_to_dataset(control(TEST_SCENARIO), V11, len(rows)).drop_vars(list(RAIN))
    forecast = xr.merge([v11_temperature, seasonal_rain], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    if dict(forecast.sizes) != {"time": 86, "lat": len(LAT), "lon": len(LON)}:
        raise ValueError("Unexpected prediction geometry")
    np.testing.assert_allclose(forecast.lat.values, LAT, atol=1.e-5, rtol=0.)
    np.testing.assert_allclose(forecast.lon.values, LON, atol=1.e-5, rtol=0.)
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / BASENAME
    temporary = output.with_suffix(".part.parquet")
    write_kaggle_submission_parquet(forecast, temporary, compression="zstd")
    checks = verify_parquet(temporary)
    change = compare_files(temporary, args.v11)
    audited = verify_audit_rows(temporary, verified_tile, row)
    checks.update(filename=BASENAME, candidate=name, members=settings["members"], tiles=len(rows),
                  independently_replayed_rows=audited, changed_rows_from_v11=change, v11_sha256=old["sha256"],
                  validation_sha256=digest(args.validation), forecast_elapsed_seconds=elapsed,
                  sources=settings["rain_sources"])
    temporary.replace(output)
    write_record(args.out / "V12-file-verification.json", checks)
    print(f"{output}: {checks['rows']:,} rows, {audited:,} exactly replayed rows, SHA-256 {checks['sha256']}", flush=True)


if __name__ == "__main__":
    main()
