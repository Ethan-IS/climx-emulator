"""Assess alternative forced-temperature regressions on public lightweight scenarios."""
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear
import xarray as xr

from native_inputs import WORK
from climx_analog import FORCINGS, TEST_SCENARIO, TRAIN_SCENARIOS, causal_smooth, forcing_features, official_file, write_json
from future_model import YEARS, observed_gmst


def sulfate(ds: xr.Dataset) -> np.ndarray:
    weights = np.cos(np.deg2rad(ds.lat))
    averaged = ds.SO2.isel(forcing_scenario=0).weighted(weights).mean(("lat", "lon"))
    return averaged.groupby("time_month.year").mean().values


def extra(history: np.ndarray, future: np.ndarray | None, periods: tuple[int, ...]) -> np.ndarray:
    data = history if future is None else np.r_[history, future]
    signal = -np.log1p(data / np.mean(history[-30:]))
    features = np.column_stack([causal_smooth(signal, period) for period in periods])
    return features if future is None else features[len(history):]


def evaluate(path: Path) -> None:
    lite = WORK / "data/lite"
    with xr.open_dataset(official_file(lite, "hist_train_1932_2014")) as source:
        history = source[list(FORCINGS)].isel(forcing_scenario=0, drop=True).load()
        historical_sulfate = sulfate(source)
    with np.load(path / "native-historical-gmst.npz") as file:
        past_time = file["years"]
        past_obs = file["temperature"]
    historic_years = history.time_year.dt.year.values
    assert len(historic_years) == len(historical_sulfate)
    historic_rows = np.searchsorted(historic_years, past_time)
    base = {"historical": forcing_features(history, None)}
    emissions = {"historical": None}
    targets = {name: observed_gmst(path / name) for name in TRAIN_SCENARIOS}
    variants = {"ghg": (), "ghg_plus_sulfate_fast": (2,), "ghg_plus_sulfate_fast_slow": (2, 15)}
    for name in (*TRAIN_SCENARIOS, TEST_SCENARIO):
        suffix = f"test_forcings_{name}" if name == TEST_SCENARIO else f"train_{name}"
        with xr.open_dataset(official_file(lite, suffix)) as source:
            base[name] = forcing_features(history, source[list(FORCINGS)].isel(forcing_scenario=0, drop=True))
            emissions[name] = sulfate(source)
    results = {}
    for mode, periods in variants.items():
        feats = base if not periods else {
            name: np.column_stack((values, extra(historical_sulfate, emissions[name], periods)))
            for name, values in base.items()
        }
        results[mode] = {}
        for target in (*TRAIN_SCENARIOS, TEST_SCENARIO):
            used = tuple(name for name in TRAIN_SCENARIOS if name != target)
            x = np.vstack((feats["historical"][historic_rows], *(feats[name] for name in used)))
            y = np.concatenate((past_obs, *(targets[name] for name in used)))
            mean, std = x.mean(axis=0), x.std(axis=0)
            x = (x - mean) / std
            penalty = np.eye(x.shape[1]) * np.sqrt(len(y) * .002)
            fitted = lsq_linear(np.vstack((x, penalty)),
                                np.r_[y - y.mean(), np.zeros(x.shape[1])], bounds=(0, np.inf))
            def forecast(name: str) -> np.ndarray:
                return (feats[name] - mean) / std @ fitted.x + y.mean()
            common_residual = gaussian_filter1d(np.mean([targets[name] - forecast(name) for name in used], axis=0),
                                                5, mode="nearest")
            estimate = forecast(target) + .65 * common_residual
            stats = {"warming_last10_minus_first10": float(estimate[-10:].mean() - estimate[:10].mean())}
            if target in targets:
                diff = estimate - targets[target]
                stats.update(annual_rmse=float(np.sqrt(np.mean(diff**2))),
                             decadal_rmse=float(np.sqrt(np.mean(gaussian_filter1d(diff, 5, mode="nearest") ** 2))),
                             bias=float(diff.mean()))
            results[mode][target] = stats
        print(mode, results[mode], flush=True)
    write_json(path / "forcing-audit.json", results)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
