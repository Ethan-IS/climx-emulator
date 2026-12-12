"""Compare precipitation trend against a stationary rain field on two held-out scenarios."""
from pathlib import Path
from dataclasses import replace
import json
import logging

import xarray as xr

from climx_analog import SEED, TRAIN_SCENARIOS, fit, load_local, predict_indices, score_indices, write_json

logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)
fold_dir = Path("improvement/lite-validation-16")
folds = json.loads((fold_dir / "verified_validation.json").read_text())
rain_indices = ("Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII")
data = load_local(Path("data/lite"))
results = {}
for target in ("ssp370", "ssp126"):
    training = tuple(s for s in TRAIN_SCENARIOS if s != target)
    fitted = fit(data, training, 16, 0.65, SEED)
    constant_projection = replace(fitted, precipitation_scale=0.0)
    predicted = predict_indices(data, constant_projection, target, SEED, rain_indices)
    with xr.open_dataset(fold_dir / f"{target}_lite_truth_indices.nc") as truth:
        stationary = score_indices(truth, predicted, rain_indices)
    dynamic = {name: folds[target]["analog"][name] for name in rain_indices}
    dynamic["nNSE"] = sum(dynamic.values()) / len(rain_indices)
    results[target] = {"stationary_precipitation": stationary, "learned_precipitation": dynamic}
    print(target, "stationary", stationary["nNSE"], "learned", dynamic["nNSE"], flush=True)
write_json(fold_dir / "precipitation_ablation.json", results)
