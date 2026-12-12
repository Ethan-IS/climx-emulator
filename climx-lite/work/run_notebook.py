from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time

from nbclient import NotebookClient
import nbformat

work = Path(__file__).resolve().parent
upstream = work / "upstream"
outputs = work.parents[1] / "outputs" / "ClimX-lite"
outputs.mkdir(parents=True, exist_ok=True)
notebook = nbformat.read(upstream / "playground.ipynb", as_version=4)

def replace(index, previous, replacement):
    cell = notebook.cells[index]
    if cell.source.count(previous) != 1:
        raise ValueError(f"Upstream cell {index} does not contain the expected starter text")
    cell.source = cell.source.replace(previous, replacement)

notebook.cells[0].source += """

Run configuration: official IPL-UV ClimX Playground, commit `142de0941414cf4b113dd44d2187b46aa53b5ae2`, on the public ClimX lite files at dataset revision `262ab0501be8808e909e768e489926356f6639e8`. The original NN architecture, five training epochs, extreme index implementations and nearest-neighbor export are used with the lite grid and fresh training. The seven verified NetCDF files are in `../data/lite` relative to the local repository. Model and preprocessing caches live in the local repository. Maps are optional after export.

[Official starter notebook](https://github.com/IPL-UV/ClimX/blob/142de0941414cf4b113dd44d2187b46aa53b5ae2/playground.ipynb) · [ClimX lite dataset](https://huggingface.co/datasets/isp-uv-es/ClimX/tree/262ab0501be8808e909e768e489926356f6639e8/lite)"""
notebook.cells[1].source += """

# Locate the adjacent checked-out starter when opened from the outputs folder.
from pathlib import Path
import os
import sys

starting_directory = Path.cwd()
source_candidates = (
    starting_directory,
    starting_directory / "climx-lite/work/upstream",
    starting_directory / "../../climx-lite/work/upstream",
)
starter_root = next(
    (path.resolve() for path in source_candidates
     if (path / "src/utils/kaggle_submission.py").is_file()),
    None,
)
if starter_root is None:
    raise FileNotFoundError("Open the notebook from the workspace or official starter directory.")
os.chdir(starter_root)
sys.path.insert(0, str(starter_root))

import dask
dask.config.set(num_workers=4)
%matplotlib inline"""
replace(5, "DATA_VERSION = 'full'", "DATA_VERSION = 'lite'")
replace(5, "data_path = Path('/data/users/climate_challenge/upload_artifacts/')", "data_path = Path('../data')")
notebook.cells[6].source = """# The standalone downloader verifies the official Hub file sizes and checksums.
data_files = list((data_path / DATA_VERSION).glob("*.nc"))
assert len(data_files) == 7, "Run download_lite.py to prepare the seven ClimX lite files."
print(f"Found {len(data_files)} local NetCDF files ({sum(p.stat().st_size for p in data_files):,} bytes).")"""
replace(7, "open_climx_virtual_datasets(data_path, DATA_VERSION)", "open_climx_virtual_datasets(data_path, DATA_VERSION, parallel=False)")
replace(10, "'n_lat': 192", "'n_lat': X_train.sizes['lat']")
replace(10, "'n_lon': 288", "'n_lon': X_train.sizes['lon']")
replace(11, "    emulator.fit", "    if model_type == 'nn':\n        trainer_params['enable_progress_bar'] = False\n    emulator.fit")
replace(11, "FIT_MODEL = False", "FIT_MODEL = True")
replace(11, "emulator.save(model_path)", "emulator.save(model_path / 'trained.ckpt' if model_type != 'climatology' else model_path)")
replace(13, "precomputed = True", "precomputed = False")
replace(13, "version='lite'", "version=DATA_VERSION")
replace(13, 'X_test.to_netcdf(preprocessing_path / "X_test.nc", encoding=encoding, compute=False)', 'X_test.to_netcdf(preprocessing_path / "X_test.nc", encoding=encoding)')
replace(13, "# Define paths for evaluation results", """# Use the same feature order for the scenario as for the fitted network.
feature_order = list(X_train.data_vars)
assert set(feature_order) == set(X_test.data_vars)
X_test = X_test[feature_order].load()
assert list(y_train.data_vars) == TARGET_VARIABLES

# Define paths for evaluation results""")
replace(14, "Path(f'submission_{DATA_VERSION}/submission_{model_type}.parquet')", "Path(f'../../../outputs/ClimX-lite/submission_climx_{DATA_VERSION}_{model_type}.parquet')")
replace(14, "ks.write_kaggle_submission_parquet(indices_pred, submission_path)", """assert dict(indices_pred.sizes) == {"time": 86, "lat": 192, "lon": 288}
np.testing.assert_array_equal(indices_pred.time.dt.year.values, np.arange(2015, 2101))
np.testing.assert_allclose(indices_pred.lat.values, LAT, rtol=0, atol=1e-9)
np.testing.assert_allclose(indices_pred.lon.values, LON, rtol=0, atol=1e-9)
indices_pred.load()
ks.write_kaggle_submission_parquet(indices_pred, submission_path)
print(f"Submission saved: {submission_path.resolve()}")""")
notebook.cells[15].source = "# Optional visualization of results"
original_plots = notebook.cells[16].source
notebook.cells[16].source = (
    "GENERATE_DIAGNOSTIC_MAPS = False\n"
    "if GENERATE_DIAGNOSTIC_MAPS:\n"
    + "\n".join("    " + line for line in original_plots.splitlines())
)
notebook.cells[17].source = """# Verify the persisted upload file, including row IDs and all prediction values.
import pandas as pd
import pyarrow.parquet as pq

file_info = pq.ParquetFile(submission_path)
assert file_info.metadata.num_rows == 4_755_456
assert file_info.schema_arrow.names == ["row_id", *ks.CLIMX_INDEX_COLUMNS]
submission = pd.read_parquet(submission_path)
ks.validate_kaggle_submission_dataframe(submission)
np.testing.assert_array_equal(submission.row_id.to_numpy(), np.arange(len(submission)))
print(f"Validated {len(submission):,} ordered rows and {len(ks.CLIMX_INDEX_COLUMNS)} finite index columns.")
print(f"File size: {submission_path.stat().st_size:,} bytes.")
"""
nbformat.validate(notebook)

stages = {
    1: "kernel setup",
    3: "logging setup",
    5: "data configuration",
    6: "local data check",
    7: "open lite data",
    8: "train preprocessing",
    10: "initialize network",
    11: "fit NN and save checkpoint",
    13: "test preprocessing, prediction and indices",
    14: "upscale indices and write Parquet",
    16: "optional diagnostics",
    17: "read back and validate Parquet",
}
started = time.perf_counter()
cell_starts = {}
timings = []
submission_elapsed = None

def on_start(cell, cell_index):
    if cell_index in stages:
        cell_starts[cell_index] = time.perf_counter()
        print(f"Start cell {cell_index:02}: {stages[cell_index]}", flush=True)

def on_executed(cell, cell_index, execute_reply):
    global submission_elapsed
    if cell_index in stages:
        end = time.perf_counter()
        status = execute_reply.get("content", {}).get("status")
        seconds = end - cell_starts[cell_index]
        timings.append({"cell": cell_index, "stage": stages[cell_index], "seconds": seconds, "status": status})
        print(f"Done cell {cell_index:02}: {seconds:.2f}s [{status}]", flush=True)
        if status == "ok" and cell_index == 14:
            submission_elapsed = end - started

class LoggedClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg.get("msg_type") == "stream":
            for line in msg.get("content", {}).get("text", "").splitlines():
                if line.strip() and "it/s" not in line and "%|" not in line:
                    print(f"  {line[:420]}", flush=True)
        return super().process_message(msg, cell, cell_index)

success = False
try:
    LoggedClient(
        notebook, timeout=2700, kernel_name="python3",
        resources={"metadata": {"path": str(upstream)}},
        on_cell_start=on_start, on_cell_executed=on_executed,
    ).execute()
    success = True
finally:
    timing_record = {
        "success": success,
        "elapsed_seconds": time.perf_counter() - started,
        "through_export_seconds": submission_elapsed,
        "recorded_local_at": datetime.now().astimezone().isoformat(),
        "cells": timings,
    }
    (work / "notebook-timing.json").write_text(json.dumps(timing_record, indent=2) + "\n")
    notebook.metadata["climx_benchmark_run"] = timing_record
    destination = outputs / "ClimX-lite-executed.ipynb" if success else work / "ClimX-lite-partial.ipynb"
    nbformat.write(notebook, destination)
    print(f"Saved {destination}", flush=True)
