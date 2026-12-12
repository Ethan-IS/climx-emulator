"""Reuse fold outputs to compare against historical daily means in physical units."""
import json
from pathlib import Path
import sys

import xarray as xr

from climx_analog import (
    annual_indices, load_local, physical_climatology, score_indices, skill_summary, write_json,
)
fold_dir = Path(sys.argv[1])
results = json.loads((fold_dir / "lite_validation.json").read_text())
lite_folder = Path("data/lite")
data = load_local(lite_folder)
calendar = data.inputs[next(iter(results))].time
daily = physical_climatology(lite_folder, calendar)
assert float(daily.pr.min()) >= 0
reference = annual_indices(daily, data.history)
for scenario, row in results.items():
    with xr.open_dataset(fold_dir / f"{scenario}_lite_truth_indices.nc") as observed:
        row["starter_climatology"] = row.pop("climatology")
        row["physical_climatology"] = score_indices(observed, reference)
    print(scenario, "physical climatology", skill_summary(row["physical_climatology"]),
          "analog", skill_summary(row["analog"]), flush=True)
write_json(fold_dir / "verified_validation.json", results)
