"""Check a forcing-path-specific global response using only permitted training weather."""
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "improvement-v10"))
from run_temperature import LITE, NATIVE_STAGE, TEST_SCENARIO, TRAIN_SCENARIOS, matched_jobs, write_json
from climx_analog import FORCINGS, forcing_features, official_file
from future_model import observed_gmst, read_forcing


def features():
    with xr.open_dataset(official_file(LITE, "hist_train_1932_2014")) as archive:
        history = archive[list(FORCINGS)].isel(forcing_scenario=0, drop=True).load()
    return {case: forcing_features(history, read_forcing(LITE, case))
            for case in (*TRAIN_SCENARIOS, TEST_SCENARIO)}


def pathway_weights(projected, trained):
    shape = len(projected), len(trained)
    weights = np.full(shape, 1. / shape[1])
    bounds = [(0., 1.) for _ in trained]
    for year, coordinates in enumerate(projected):
        matrix = trained[:, year]
        centered = matrix - coordinates
        range_size = np.sum(np.var(matrix, axis=0))
        penalty = max(.0025, .08 * range_size)
        def objective(values):
            return np.sum((values @ centered) ** 2) + penalty * np.sum((values - weights[year]) ** 2)
        fit = minimize(objective, weights[year], bounds=bounds,
                       constraints=[{"type": "eq", "fun": lambda values: np.sum(values) - 1.}])
        if not fit.success:
            raise ArithmeticError(fit.message)
        weights[year] = fit.x
    return gaussian_filter1d(weights, 3., axis=0, mode="nearest")


def main():
    exogenous = features()
    observed = {case: observed_gmst(NATIVE_STAGE / case) for case in TRAIN_SCENARIOS}
    results = {}
    for target in (*TRAIN_SCENARIOS, TEST_SCENARIO):
        (job,), _ = matched_jobs(target, HERE, rows=[0])
        state = job.core.state
        train = job.core.training
        coefficient = state.corrections["global_coefficients"]
        center = state.corrections["global_feature_mean"]
        scale = state.corrections["global_feature_scale"]
        bias = state.corrections["global_intercept"]
        contribution = {case: (exogenous[case] - center) / scale * coefficient for case in (*train, target)}
        residual = np.stack([observed[case] - (bias + contribution[case].sum(axis=1)) for case in train])
        paths = np.stack([contribution[case] for case in train])
        weights = pathway_weights(contribution[target], paths)
        raw = state.corrections["raw"]
        low, high = paths.sum(axis=-1).min(axis=0), paths.sum(axis=-1).max(axis=0)
        distance = np.maximum(np.maximum(low - raw + bias, raw - bias - high), 0.)
        confidence = np.exp(-.5 * (distance / .44) ** 2)
        moisture = gaussian_filter1d(np.sum(weights.T * residual, axis=0) - residual.mean(axis=0), 5., mode="nearest")
        variants = {
            "existing": state.projected,
            "forcing_path_weighted": state.projected + .65 * confidence * moisture,
            "half_strength": state.projected + .325 * confidence * moisture,
        }
        if target in observed:
            rows = {name: {
                "rmse_kelvin": float(np.sqrt(np.mean((values - observed[target]) ** 2))),
                "mean_bias_kelvin": float(np.mean(values - observed[target])),
                "late_mean_bias_kelvin": float(np.mean(values[-20:] - observed[target][-20:])),
            } for name, values in variants.items()}
        else:
            rows = {name: {
                "mean_shift_kelvin": float(np.mean(values - state.projected)),
                "late_mean_shift_kelvin": float(np.mean(values[-20:] - state.projected[-20:])),
            } for name, values in variants.items()}
        results[target] = rows
        print(target, rows, flush=True)
    write_json(HERE / "forcing-pathway-screen.json", {
        "scope": "A global mean forcing pathway diagnostic, not an annual extremes prediction or nNSE.",
        "scenarios": results,
    })


if __name__ == "__main__":
    main()
