"""Separate V4 mean bias from the timing error in the five held-out cases."""
from pathlib import Path
import sys

import numpy as np
import xarray as xr

from weather_moments import WORK
from climx_analog import CLIMX_INDEX_COLUMNS, rnNSE, write_json
from run_v4 import files_to_dataset

sys.path.insert(0, str(WORK / "improvement-v3"))
from remaining_errors import region_weights, score


def residuals(truth: xr.Dataset, predicted: xr.Dataset, weights: np.ndarray) -> dict:
    truth, predicted = xr.align(truth, predicted, join="exact")
    years = truth.sizes["time"]
    output = {}
    for name in CLIMX_INDEX_COLUMNS:
        observed = truth[name].transpose("time", "lat", "lon").fillna(0).values.reshape(years, -1).astype(np.float64)
        forecast = predicted[name].transpose("time", "lat", "lon").fillna(0).values.reshape(years, -1).astype(np.float64)
        error = observed - forecast
        variance = observed.var(axis=0)
        start = score(variance, np.square(error).mean(axis=0), weights)
        no_bias = score(variance, error.var(axis=0), weights)
        no_forecast_anomalies = score(variance, np.square(observed - forecast.mean(axis=0)).mean(axis=0), weights)
        output[name] = {"v4": start, "remove_observed_mean_error": no_bias,
                        "remove_all_forecast_anomalies": no_forecast_anomalies}
    return output


def main() -> None:
    result = {}
    for resolution, case in [("lite", case) for case in ("ssp126", "ssp370", "ssp585")] + [
            ("native", case) for case in ("ssp126", "ssp370")]:
        label = f"{resolution}/{case}"
        reference = WORK / "improvement-v4"
        native = resolution == "native"
        prediction = files_to_dataset(reference / f"joint-{resolution}-{case}", "joint", 8 if native else 3)
        if native:
            truth = files_to_dataset(reference / f"native-{case}", "truth", 8)
            region, coordinate = rnNSE._decode_mask()
            latitude = np.abs(prediction.lat.values[:, None] - np.asarray(coordinate)).argmin(axis=1)
            longitude = np.arange(2, region.shape[1], 4)
            sampled = region[latitude[:, None], longitude]
            area = np.cos(np.deg2rad(np.asarray(coordinate)[latitude]))[:, None]
            weights = np.stack([(area * (sampled == code)).ravel() for code in np.unique(sampled[sampled >= 0])])
        else:
            path = WORK / "improvement/lite-validation-16" / f"{case}_lite_truth_indices.nc"
            with xr.open_dataset(path) as store:
                truth = store[list(CLIMX_INDEX_COLUMNS)].load()
            prediction = prediction.assign_coords(lat=truth.lat, lon=truth.lon)
            weights = region_weights(truth.lat.values, truth.lon.values)
        scores = residuals(truth, prediction, weights)
        result[label] = scores
        lowest = sorted(scores, key=lambda name: scores[name]["v4"])[:6]
        rows = [(name, *(round(v, 5) for v in scores[name].values())) for name in lowest]
        print(label, rows, flush=True)
    write_json(Path(__file__).parent / "v4-error-attribution.json", {
        "scope": "Held-out observations were used for diagnosis only. No diagnostic values enter weather forecasts.",
        "scores": result,
    })


if __name__ == "__main__":
    main()
