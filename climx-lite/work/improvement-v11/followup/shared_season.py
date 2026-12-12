"""Measure cross-scenario transfer of seasonal anomalies after initialization."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bias-model"))
from run_v11 import TRAIN_SCENARIOS, checked_inputs, write_json
from climx_analog import rnNSE
from native_inputs import DAYS_IN_MONTH, SAMPLE_LAT, SAMPLE_LON

FIELDS = ("tasmin", "tasmax", "pr")
MONTH_START = np.r_[0, DAYS_IN_MONTH.cumsum()[:-1]]
NORMAL_YEARS = np.arange(3, 30)
PERIODS = {"2015_jan_mar": slice(0, 3), "2015_may_dec": slice(4, 12),
           "2016": slice(12, 24), "2017": slice(24, 36)}


def monthly(root, case, field, rows, cols):
    source = np.load(root / case / f"{field}_truth.npy", mmap_mode="r")
    periods = len(NORMAL_YEARS) + 3
    years = source[:periods * 365].reshape(periods, 365, len(SAMPLE_LAT), len(SAMPLE_LON))
    output = []
    for i in range(periods):
        values = years[i][:, rows, cols]
        means = np.add.reduceat(values, MONTH_START, axis=0, dtype=np.float64) / DAYS_IN_MONTH[:, None]
        output.append(np.log1p(means * 86400.) if field == "pr" else means)
    return np.stack(output)


def fit_reference(training, climate, values, state):
    train_climate = np.concatenate([climate[case][NORMAL_YEARS] for case in training])
    train_values = np.concatenate([values[case][NORMAL_YEARS] for case in training])
    pivot = train_climate.mean()
    center = train_values.mean(axis=0)
    anomaly = train_climate - pivot
    slope = np.einsum("t,tms->ms", anomaly, train_values - center, optimize=False)
    slope /= anomaly @ anomaly + len(anomaly) * .37**2
    fit = center + anomaly[:, None, None] * slope
    variance = np.mean((train_values - fit) ** 2, axis=0)
    normal_train = [center + (climate[case][:3, None, None] - pivot) * slope for case in training]
    normal_target = center + (state[:3, None, None] - pivot) * slope
    initialization = np.stack([values[case][:3] - normal for case, normal in zip(training, normal_train, strict=True)])
    return initialization.reshape(len(training), 36, -1), variance, normal_target.reshape(36, -1)


def stability(residuals, dispersion, region_weights):
    difference = (residuals[0] - residuals[1]) ** 2
    native_variance = np.tile(dispersion, (3, 1))
    ratio = (difference @ region_weights.T) / (2. * native_variance @ region_weights.T).clip(1.e-7)
    return .60 * (1. - ratio).clip(0., 1.)


def evaluate(observed, original, candidate, region_weights, period):
    old = ((observed[period] - original[period]) ** 2).mean(axis=0) @ region_weights.T
    new = ((observed[period] - candidate[period]) ** 2).mean(axis=0) @ region_weights.T
    a, b = float(np.sqrt(old.mean())), float(np.sqrt(new.mean()))
    return {"climate_normal_rmse": a, "shared_anomaly_rmse": b, "relative_rmse_reduction": 1. - b / a,
            "regions_improved": int(np.count_nonzero(new < old))}


def main():
    mask, latitude = rnNSE._decode_mask()
    subset = mask[SAMPLE_LAT[:, None], SAMPLE_LON]
    rows, cols = np.nonzero(subset >= 0)
    zones = subset[rows, cols]
    unique, region_index = np.unique(zones, return_inverse=True)
    area = np.cos(np.deg2rad(latitude[SAMPLE_LAT[rows]]))
    weights = np.stack([area * (zones == zone) for zone in unique])
    weights /= weights.sum(axis=1, keepdims=True)
    assert weights.shape == (46, 1746)
    jobs = {case: checked_inputs(case, HERE, [0])[0][0].core for case in TRAIN_SCENARIOS}
    details = {case: {} for case in TRAIN_SCENARIOS}
    for field in FIELDS:
        values = {case: monthly(jobs[case].root, case, field, rows, cols) for case in TRAIN_SCENARIOS}
        for case, tile in jobs.items():
            state = tile.state
            training = tile.training
            assert state.holdout_observed is None and case not in training
            anomaly, variance, reference = fit_reference(training, state.training, values, state.projected)
            gate = stability(anomaly, variance, weights)
            fitted = reference + gate[:, region_index] * anomaly.mean(axis=0)
            actual = values[case][:3].reshape(36, -1)
            periods = {label: evaluate(actual, reference, fitted, weights, part) for label, part in PERIODS.items()}
            details[case][field] = periods
            print(case, field, {key: round(v["relative_rmse_reduction"], 5) for key, v in periods.items()}, flush=True)
    write_json(HERE / "shared-season.json", {"metric": "Area-weighted RMSE of monthly physical weather fields",
                                              "holdouts": details})


if __name__ == "__main__":
    main()
