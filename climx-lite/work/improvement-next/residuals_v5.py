"""Measure the remaining V5 mean error using the withheld data for diagnosis only."""
import json
from pathlib import Path
import sys

import numpy as np
import xarray as xr

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "improvement-v5"))

from diagnose_v4 import region_weights, residuals
from run_v5 import CLIMX_INDEX_COLUMNS, files_to_dataset, rnNSE, write_json


def main() -> None:
    v5 = WORK / "improvement-v5"
    benchmark = json.loads((v5 / "paired-validation-final.json").read_text())
    chosen = benchmark["selected"]
    results = {}
    mask, coordinate = rnNSE._decode_mask()
    for scope, record in benchmark["folds"].items():
        resolution, case = scope.split("/")
        native = resolution == "native"
        config = record["configuration"]
        prediction = files_to_dataset(v5 / "confirmation" / f"trial-{resolution}-{case}", chosen, 8 if native else 3)
        if native:
            truth = files_to_dataset(WORK / "improvement-v4" / f"native-{case}", "truth", 8)
            latitude, longitude = config["latitude_indices"], config["longitude_indices"]
            regions = mask[np.ix_(latitude, longitude)]
            area = np.cos(np.deg2rad(np.asarray(coordinate)[latitude]))[:, None]
            weights = np.stack([(area * (regions == code)).ravel() for code in np.unique(regions[regions >= 0])])
        else:
            path = WORK / "improvement/lite-validation-16" / f"{case}_lite_truth_indices.nc"
            with xr.open_dataset(path) as data:
                truth = data[list(CLIMX_INDEX_COLUMNS)].load().fillna(0)
            prediction = prediction.assign_coords(lat=truth.lat, lon=truth.lon)
            weights = region_weights(truth.lat.values, truth.lon.values)
        diagnosis = {}
        for index, scores in residuals(truth, prediction, weights).items():
            baseline = record["scores"][chosen]["indices"][index]
            np.testing.assert_allclose(scores["v4"], baseline, atol=1e-7, rtol=0.)
            without_bias = scores["remove_observed_mean_error"]
            diagnosis[index] = {"v5": baseline, "remove_observed_mean_error": without_bias,
                                "mean_bias_component": without_bias - baseline,
                                "remove_forecast_anomalies": scores["remove_all_forecast_anomalies"]}
        results[scope] = diagnosis
        ordered = sorted(diagnosis, key=lambda index: -diagnosis[index]["mean_bias_component"])[:6]
        print(scope, [(name, round(diagnosis[name]["mean_bias_component"], 6)) for name in ordered], flush=True)
    write_json(Path(__file__).with_name("v5-residual-attribution.json"), {
        "scope": "Withheld targets are used for error diagnosis only; they never enter weather forecasts.",
        "results": results,
    })


if __name__ == "__main__":
    main()
