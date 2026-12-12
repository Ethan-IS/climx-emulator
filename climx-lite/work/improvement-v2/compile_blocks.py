"""Score stitched out-of-fold native forecasts using the official region metric."""
from pathlib import Path
import json
import sys

import numpy as np
import xarray as xr

from native_inputs import SAMPLE_LAT, SAMPLE_LON
from climx_analog import skill_summary, write_json
from climx_native import merge_tiles, sampled_score
from future_runner import merge
from future_model import YEARS

base = Path(sys.argv[1])
interrupted = Path(sys.argv[2])
runs = [base / f"benchmark-block-{fold}" for fold in (0, 1)]
logs = [json.loads((run / "run.json").read_text()) for run in runs]
truth = merge_tiles(interrupted, "-truth.nc")
variants = tuple(logs[0]["configuration"]["variants"])
assert variants == tuple(logs[1]["configuration"]["variants"])
coverage = []
for log, run in zip(logs, runs):
    withheld = log["configuration"]["heldout_calendar_years"]
    assert len(withheld) == len(set(withheld))
    coverage.extend(withheld)
    with np.load(run / "daily_emulator_parameters.npz") as weights:
        for name in weights.files:
            if name.endswith("_year"):
                assert not set(weights[name]).intersection(withheld)
assert sorted(coverage) == YEARS.tolist()

models = {"v1": merge_tiles(interrupted, ".nc")}
for variant in variants:
    parts = [
        merge(run, variant, 8)
        for run in runs
    ]
    forecasts = [
        prediction.isel(time=np.isin(YEARS, entry["configuration"]["heldout_calendar_years"]))
        for prediction, entry in zip(parts, logs)
    ]
    models[variant] = xr.concat(forecasts, dim="time").sortby("time")

result = {}
for start, stop in ((2015, 2100), (2015, 2057), (2058, 2100)):
    for name, data in models.items():
        selected = dict(time=slice(str(start), str(stop)))
        metrics = sampled_score(truth.sel(selected), data.sel(selected), SAMPLE_LAT, SAMPLE_LON)
        result.setdefault(f"{start}-{stop}", {})[name] = {"summary": skill_summary(metrics), "indices": metrics}
        print(start, stop, name, skill_summary(metrics), flush=True)
write_json(base / "blocked-backtest.json", {
    "design": "Two complementary alternating five-year blocks in the same scenario. v1 held out the complete scenario.",
    "land_cells": logs[0]["land_cells"], "land_regions": logs[0]["land_regions"], "scores": result,
})
