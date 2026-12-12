"""Summarize existing full-native validation without fitting a submission model."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "improvement"))
from climx_analog import CLIMX_INDEX_COLUMNS, skill_summary, write_json
from climx_native import merge_tiles, sampled_score

root = Path(sys.argv[1])
report = json.loads((root / "ssp370_run.json").read_text())
position = report["configuration"]
lat, lon = np.array(position["latitude"]), np.array(position["longitude"])
truth, v1 = merge_tiles(root, "-truth.nc"), merge_tiles(root, ".nc")
truth, v1 = truth.fillna(0), v1.fillna(0)
diagnostics = {}
for start, stop in ((2015, 2100), (2015, 2057), (2058, 2100)):
    selected = dict(time=slice(str(start), str(stop)))
    real, baseline = truth.sel(selected), v1.sel(selected)
    bias = (baseline - real).mean("time")
    # Neither held-out truth nor diagnostic index maps are used by the forecasting pipeline.
    offset_removed = baseline - bias
    real_trend = xr.Dataset({
        name: (real[name].dims, gaussian_filter1d(real[name].values, sigma=8, axis=0, mode="nearest"))
        for name in CLIMX_INDEX_COLUMNS
    }, coords=real.coords)
    diagnostics[f"{start}-{stop}"] = {}
    for method, candidate in (("v1", baseline), ("oracle_mean_bias_removed", offset_removed), ("smooth_truth", real_trend)):
        scores = sampled_score(real, candidate, lat, lon) if len(candidate.time) == 86 else None
        if scores is None:
            import pandas as pd
            from climx_analog import LAT, LON, rnNSE
            scores = {}
            for name in CLIMX_INDEX_COLUMNS:
                actual = np.zeros((len(real.time), len(LAT), len(LON)), dtype=np.float32)
                estimate = np.zeros_like(actual)
                actual[:, lat[:, None], lon] = real[name].transpose("time", "lat", "lon").values
                estimate[:, lat[:, None], lon] = candidate[name].transpose("time", "lat", "lon").values
                scores[name] = rnNSE.score(pd.DataFrame({name: actual.ravel()}), pd.DataFrame({name: estimate.ravel()}), "row_id")
            scores["nNSE"] = float(np.mean(list(scores.values())))
        diagnostics[f"{start}-{stop}"][method] = {"metrics": skill_summary(scores), "indices": scores}
        print(start, stop, method, skill_summary(scores), flush=True)
write_json(Path(sys.argv[2]), diagnostics)
