"""Re-score three scenario holdouts and compare the requested extremes against V10."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import xarray as xr

from regional_temperature import MODES
from run_v11 import HERE, V10, reference_dir
from run_temperature import CLIMX_INDEX_COLUMNS, RAIN, TRAIN_SCENARIOS, baseline_paths, read, rnNSE, tile_files, write_json
from climx_native import sampled_score as official_score

METRICS = ("TR", "FD", "TNn", "nNSE")
SEASONAL = "asymmetric-season"


def weighted_errors(truth, predictions, latitude, longitude, name):
    mask, lat = rnNSE._decode_mask()
    zones = mask[latitude[:, None], longitude].ravel()
    area = np.broadcast_to(np.cos(np.deg2rad(lat[latitude]))[:, None],
                           (len(latitude), len(longitude))).ravel()
    actual = truth[name].transpose("time", "lat", "lon").fillna(0).values.reshape(len(truth.time), -1).astype(np.float64)
    active = (zones >= 0) & (np.var(actual, axis=0) > rnNSE._VAR_EPS_SQ)
    identifiers, weights = zones[active], area[active]
    width = int(zones.max()) + 1
    mass = np.bincount(identifiers, weights=weights, minlength=width)
    valid = mass > 0.
    errors = {}
    for label, model in predictions.items():
        forecast = model[name].transpose("time", "lat", "lon").fillna(0).values.reshape(len(truth.time), -1).astype(np.float64)
        residual = forecast[:, active] - actual[:, active]
        mse = np.bincount(identifiers, weights=np.mean(residual ** 2, axis=0) * weights, minlength=width)
        bias = np.bincount(identifiers, weights=np.mean(residual, axis=0) * weights, minlength=width)
        errors[label] = {
            "rmse": float(np.sqrt(np.mean(mse[valid] / mass[valid]))),
            "mean_bias": float(np.mean(bias[valid] / mass[valid])),
        }
    return errors


def comparison(root, case):
    path = root / f"validation-{case}"
    run = read(path / "run.json")
    config = run["configuration"]
    reference = read(reference_dir(case) / "run.json")["configuration"]
    eligible = [source for source in TRAIN_SCENARIOS if source != case]
    if config["target"] != case or config["train"] != eligible or case in config["calibration_sources"]:
        raise ValueError(f"{case}: fitted data include a withheld scenario")
    if config["donor_sources"] != eligible or config["fitted_gmst_from"] != eligible:
        raise ValueError(f"{case}: held-out forcing data or weather entered fitting")
    required = ("tile_rows", "latitude_indices", "longitude_indices", "members", "batch", "index_years")
    if any(config[key] != reference[key] for key in required):
        raise ValueError(f"{case}: V10 and V11 do not use the same conditions")
    rows = config["tile_rows"]
    forecasts = {"v10": tile_files(reference_dir(case), V10, rows)}
    forecasts.update({mode: tile_files(path, mode, rows) for mode in config["modes"]})
    season = HERE.parent / f"season-{case}"
    previous = read(season / "run.json")
    old_config = previous["configuration"]
    source = HERE.parent / "seasonal_response.py"
    seasonal_source = hashlib.sha256(source.read_bytes()).hexdigest()
    if (old_config["control_sha256"] != config["control_run_sha256"]
            or old_config["sources"][source.name] != seasonal_source
            or config["sources"]["improvement-v11/seasonal_response.py"] != seasonal_source
            or any(old_config[key] != config[key] for key in (*required, "target", "train", "fitted_gmst_from",
                                                             "donor_sources", "used_latitude_indices"))):
        raise ValueError(f"{case}: the seasonal-only ablation uses different conditions")
    forecasts[SEASONAL] = xr.merge([forecasts["v10"][list(RAIN)], tile_files(season, SEASONAL, rows)], join="exact")
    truth = tile_files(baseline_paths(case)[-1], "truth", rows)
    geography = tuple(np.asarray(config[name]) for name in ("used_latitude_indices", "longitude_indices"))
    details = {}
    for mode, model in forecasts.items():
        xr.testing.assert_equal(model[list(RAIN)], forecasts["v10"][list(RAIN)])
        xr.testing.assert_equal(model.isel(time=[0]), forecasts["v10"].isel(time=[0]))
        exact = official_score(truth, model, *geography)
        values = previous["scores"][mode] if mode == SEASONAL else run["scores"][mode]
        np.testing.assert_allclose([exact[key] for key in values], list(values.values()), atol=3.e-10, rtol=0.)
        details[mode] = {"nNSE": {key: exact[key] for key in (*CLIMX_INDEX_COLUMNS, "nNSE")}}
    for name in METRICS[:-1]:
        for mode, error in weighted_errors(truth, forecasts, *geography, name).items():
            details[mode][name] = error
    return details


def summary(folds, modes):
    return {mode: {
        name: float(np.mean([models[mode]["nNSE"][name] for models in folds.values()]))
        for name in METRICS
    } for mode in modes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--selected", choices=MODES)
    args = parser.parse_args()
    folds = {}
    for case in TRAIN_SCENARIOS:
        folds[case] = comparison(args.runs, case)
        for mode, measures in folds[case].items():
            print(case, mode, {v: measures["nNSE"][v] for v in METRICS}, flush=True)
    modes = tuple(folds["ssp370"])
    average = summary(folds, modes)
    delta = {
        mode: {key: estimate[key] - average["v10"][key] for key in METRICS} for mode, estimate in average.items()
        if mode != "v10"
    }
    direct = {mode: {key: average[mode][key] - average[SEASONAL][key] for key in METRICS} for mode in MODES
              if mode in average}
    write_json(args.out, {"folds": folds, "average_nNSE": average, "delta_from_v10": delta,
                         "delta_from_seasonal_only": direct,
                         "selected": args.selected, "land_cells": 1746, "ar6_regions": 46, "members": 48})
    print("three-fold changes", delta, flush=True)


if __name__ == "__main__":
    main()
