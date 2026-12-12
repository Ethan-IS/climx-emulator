"""Cross-check a common fast and slow warming response on the three SSP holdouts."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "improvement-v13"))
from run_quantile import record
from run_temperature import LITE, NATIVE_STAGE, TEST_SCENARIO, TRAIN_SCENARIOS, matched_jobs
from climx_analog import FORCINGS, causal_smooth, official_file
from future_model import observed_gmst

EARLY = "hist_train_1850_1931"
LATE = "hist_train_1932_2014"
MODES = ("greenhouse", "greenhouse-and-aerosol")


def regional_mean(latitude, surfaces):
    weights = np.cos(np.deg2rad(latitude))
    weights /= weights.sum() * surfaces.shape[-1]
    return np.einsum("tij,i->t", surfaces, weights, optimize=False)


def historical_temperature(suffix):
    with h5py.File(official_file(LITE, suffix), "r") as handle:
        by_day = regional_mean(handle["lat"][:], handle["tas"][0])
    boundaries = np.arange(0, len(by_day), 365)
    return np.add.reduceat(by_day, boundaries) / np.diff(np.r_[boundaries, len(by_day)])


def measured_history():
    old = historical_temperature(EARLY)
    recent = historical_temperature(LATE)
    with np.load(NATIVE_STAGE / "native-historical-gmst.npz") as file:
        years, raw = file["years"], file["temperature"]
        np.testing.assert_array_equal(years, np.arange(1932, 2015))
    difference = float(np.mean(raw - recent))
    return np.r_[old + difference, raw], difference


def read_forcings(suffix):
    with h5py.File(official_file(LITE, suffix), "r") as handle:
        gases = np.stack([handle[name][0] for name in FORCINGS], axis=1).astype(np.float64)
        grid = handle["lat"][:]
        sulfate = np.asarray(handle["SO2"][0], dtype=np.float64) + handle["SO4_PR"][0]
        carbon = np.asarray(handle["BC_AX"][0], dtype=np.float64) + handle["BC_N"][0]
        sulfate = regional_mean(grid, sulfate).reshape(len(gases), 12).mean(axis=1)
        carbon = regional_mean(grid, carbon).reshape(len(gases), 12).mean(axis=1)
    return np.column_stack((np.log(gases[:, 0]), np.sqrt(gases[:, 1]), np.sqrt(gases[:, 2]),
                            -np.log1p(sulfate / 1.e8), np.log1p(carbon / 1.e7)))


def fit_positive(design, truth, weights, aerosol):
    scale = design.std(axis=0).clip(1.e-6)
    center = np.average(design, weights=weights, axis=0)
    origin = float(np.average(truth, weights=weights))
    normalized = (design - center) / scale
    penalty = np.full(design.shape[1], .012) * np.sum(weights)
    if aerosol:
        penalty[3:] *= 2.
    regularizer = np.diag(np.sqrt(penalty))
    model = lsq_linear(np.concatenate((normalized * np.sqrt(weights[:, None]), regularizer)),
                       np.r_[(truth - origin) * np.sqrt(weights), np.zeros(len(scale))],
                       bounds=(0., np.inf))
    if not model.success:
        raise ValueError("Non-negative forcing response fit failed")
    return model.x / scale, origin - float(center @ (model.x / scale))


def optimum(history, future, reality, act, allow, target, aerosol):
    n = len(history)
    columns = 5 if aerosol else 3
    source = {name: np.concatenate((history, future[name]))[:, :columns] for name in (*allow, target)}
    for name, values in source.items():
        source[name] = values - values[0]
    truth = np.concatenate((reality, *(act[name] for name in allow)))
    weights = np.r_[np.full(82,.47), np.ones(n-82), np.full(86*len(allow),1.13)]
    times = np.r_[np.arange(1850,2015), *([np.arange(2015,2101)]*len(allow))]
    folds = ((1880, 1919), (1955, 1984), (1995, 2028), (2038, 2059), (2077, 2099))
    masks = [(low <= times) & (times <= high) for low, high in folds]
    candidate = None
    for fast, slow, mix in product((1.5, 3., 5., 7.), (17., 30., 52., 85.), (.46,.65,.84)):
        response = {name: mix * causal_smooth(values, fast) + (1.-mix) * causal_smooth(values, slow)
                    for name, values in source.items()}
        design = np.concatenate((response[allow[0]][:n], *(response[name][n:] for name in allow)))
        errors = []
        for mask in masks:
            coefficients, offset = fit_positive(design[~mask], truth[~mask], weights[~mask], aerosol)
            missed = truth[mask] - (design[mask] @ coefficients + offset)
            errors.append(np.average(missed ** 2, weights=weights[mask]))
        skill = float(np.mean(errors))
        if candidate is None or skill < candidate[0]:
            candidate = (skill, fast, slow, mix, response, design)
    loss, fast, slow, mix, response, design = candidate
    gains, intercept = fit_positive(design, truth, weights, aerosol)
    paths = {name: value[n:] @ gains + intercept for name,value in response.items()}
    residual = np.mean([act[name] - paths[name] for name in allow], axis=0)
    forecast = paths[target] + .48 * gaussian_filter1d(residual, 5., mode="nearest")
    return forecast, {"fast_half_life_years": fast, "slow_half_life_years": slow, "fast_weight": mix,
                      "within_training_time_block_rmse": float(np.sqrt(loss))}


def main():
    hist_g, adjustment = measured_history()
    history = read_forcings(LATE)
    names = (*TRAIN_SCENARIOS, TEST_SCENARIO)
    forcing = {name: read_forcings(f"test_forcings_{name}" if name == TEST_SCENARIO else f"train_{name}")
               for name in names}
    reality = {name: observed_gmst(NATIVE_STAGE / name) for name in TRAIN_SCENARIOS}
    output = {}
    for case in names:
        jobs, _ = matched_jobs(case, HERE, rows=[0])
        tile = jobs[0].core
        local = {name: reality[name] for name in tile.training}
        paths = {mode: optimum(history, forcing, hist_g, local, tile.training, case, mode == MODES[1])
                 for mode in MODES}
        paths["v13"] = (tile.state.projected,{})
        rows = {}
        for mode,(trajectory, info) in paths.items():
            rows[mode] = {"fit":info, "average_delta_from_v13": float(np.mean(trajectory - tile.state.projected)),
                          "trajectory_kelvin": trajectory.tolist()}
            if case in reality:
                gaps = trajectory - reality[case]
                rows[mode].update(rmse_kelvin=float(np.sqrt(np.mean(gaps**2))),
                                  late_mean_bias_kelvin=float(np.mean(gaps[-20:])))
        print(case, {mode: (values.get("rmse_kelvin"), values.get("late_mean_bias_kelvin"))
                     for mode, values in rows.items()},flush=True)
        output[case]=rows
    record(HERE/"climate-response-diagnostic.json",{"scope":"Global mean temperature diagnostics, not annual nNSE",
                                                  "historical_lite_offset_kelvin":adjustment,"scenarios":output})


if __name__ == "__main__":
    main()
