"""Read every local ClimX Parquet row and validate the published main-track layout."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

from climx_analog import CLIMX_INDEX_COLUMNS, write_json

DAYS = {"FD", "SU", "ID", "TR", "WSDI", "CSDI", "GSL", "CDD", "CWD", "R10mm"}
NONNEGATIVE = DAYS | {"Rx5day", "R95p", "SDII"}
ROWS = 86 * 192 * 288

def check(path: Path) -> dict:
    started = time.perf_counter()
    file = pq.ParquetFile(path)
    assert file.metadata.num_rows == ROWS
    assert file.schema_arrow.names == ["row_id", *CLIMX_INDEX_COLUMNS]
    offset, wet_rows = 0, 0
    limits = {name: {"min": float("inf"), "max": float("-inf")} for name in CLIMX_INDEX_COLUMNS}
    for batch in file.iter_batches(batch_size=131_072):
        stop = offset + batch.num_rows
        np.testing.assert_array_equal(batch.column(0).to_numpy(), np.arange(offset, stop))
        for i, name in enumerate(CLIMX_INDEX_COLUMNS, start=1):
            values = batch.column(i).to_numpy()
            assert np.isfinite(values).all(), f"{name} has non-finite values"
            low, high = float(values.min()), float(values.max())
            assert name not in DAYS or 0 <= low <= high <= 366, (name, low, high)
            assert name not in NONNEGATIVE or low >= 0, (name, low)
            if name == "R10mm":
                wet_rows += int(np.count_nonzero(values))
            limits[name]["min"] = min(limits[name]["min"], low)
            limits[name]["max"] = max(limits[name]["max"], high)
        offset = stop
    assert offset == ROWS and wet_rows > 0
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {
        "filename": path.name, "bytes": path.stat().st_size, "sha256": digest,
        "rows": ROWS, "index_columns": list(CLIMX_INDEX_COLUMNS), "r10mm_nonzero_rows": wet_rows,
        "ranges": limits, "elapsed_seconds": time.perf_counter() - started,
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = check(args.path)
    write_json(args.out, result)
    print(f"{result['rows']:,} rows / 15 finite index columns / {result['r10mm_nonzero_rows']:,} nonzero R10mm rows")
    print(f"{result['bytes']:,} bytes / SHA-256 {result['sha256']}")

if __name__ == "__main__":
    main()
