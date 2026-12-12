import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import xarray as xr

work = Path(__file__).resolve().parent
source = work / "upstream"
sys.path.insert(0, str(source))
from src.utils.kaggle_submission import CLIMX_INDEX_COLUMNS
from src.utils.original_data_values import LAT, LON

started = time.perf_counter()
parquet_file = work.parents[1] / "outputs/ClimX-lite/submission_climx_lite_nn.parquet"
expected_rows = 86 * len(LAT) * len(LON)
columns = ("row_id", *CLIMX_INDEX_COLUMNS)
boundary_points = (
    (0, 0, 0), (0, 0, 287), (0, 191, 0), (0, 191, 287),
    (1, 33, 121), (15, 119, 28), (39, 82, 159), (51, 123, 236),
    (85, 0, 0), (85, 0, 287), (85, 191, 0), (85, 191, 287),
)
sample_rows = {
    (year_index * len(LAT) + latitude_index) * len(LON) + longitude_index: (
        year_index, latitude_index, longitude_index
    )
    for year_index, latitude_index, longitude_index in boundary_points
}

reader = pq.ParquetFile(parquet_file)
assert reader.metadata.num_rows == expected_rows
assert tuple(reader.schema_arrow.names) == columns
offset = 0
target_summary = {name: {"min": float("inf"), "max": float("-inf")} for name in CLIMX_INDEX_COLUMNS}
samples = {}
for batch in reader.iter_batches(batch_size=131_072):
    row_ids = batch.column(0).to_numpy()
    stop = offset + len(row_ids)
    np.testing.assert_array_equal(row_ids, np.arange(offset, stop))
    selected = [row for row in sample_rows if offset <= row < stop]
    for column_number, name in enumerate(CLIMX_INDEX_COLUMNS, start=1):
        values = batch.column(column_number).to_numpy()
        assert np.isfinite(values).all(), name
        target_summary[name]["min"] = min(target_summary[name]["min"], float(values.min()))
        target_summary[name]["max"] = max(target_summary[name]["max"], float(values.max()))
        for row in selected:
            samples.setdefault(row, {})[name] = float(values[row - offset])
    offset = stop
assert offset == expected_rows

# A separate coordinate calculation checks the writer's row order and edge extrapolation.
with xr.open_dataset(source / "results_lite/nn_indices.nc") as coarse:
    assert dict(coarse.sizes) == {"time": 86, "lat": 12, "lon": 18}
    np.testing.assert_array_equal(coarse["time"].dt.year.values, np.arange(2015, 2101))
    latitudes, longitudes = coarse.lat.values, coarse.lon.values
    for row, (year_index, latitude_index, longitude_index) in sample_rows.items():
        source_latitude = int(np.abs(latitudes - LAT[latitude_index]).argmin())
        source_longitude = int(np.abs(longitudes - LON[longitude_index]).argmin())
        expected_values = coarse.isel(time=year_index, lat=source_latitude, lon=source_longitude)
        reference = np.array([float(expected_values[name].values) for name in CLIMX_INDEX_COLUMNS])
        actual = [samples[row][name] for name in CLIMX_INDEX_COLUMNS]
        np.testing.assert_allclose(actual, np.nan_to_num(reference, nan=0.0), rtol=1e-7, atol=1e-9)

with parquet_file.open("rb") as handle:
    digest = hashlib.file_digest(handle, "sha256").hexdigest()
stats = {
    "rows": expected_rows,
    "columns": list(columns),
    "finite": True,
    "ordered_row_ids": True,
    "coordinate_sample_rows": len(sample_rows),
    "size_bytes": parquet_file.stat().st_size,
    "sha256": digest,
    "seconds": time.perf_counter() - started,
    "target_summary": target_summary,
}
(work / "verification.json").write_text(json.dumps(stats, indent=2) + "\n")
print(f"Verified {expected_rows:,} rows and {len(columns) - 1} indices, including {len(sample_rows)} grid probes.")
print(f"{stats['size_bytes']:,} bytes, sha256={digest}, {stats['seconds']:.2f}s")
print("Constant columns:", [name for name, limits in target_summary.items() if limits["min"] == limits["max"]])
