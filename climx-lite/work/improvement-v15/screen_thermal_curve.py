"""Check whether a curved regional warming response transfers to omitted scenarios."""
from __future__ import annotations

from statistics import fmean
import time

import numpy as np

from rain_donors import HERE
from run_threshold_weather import TRAIN_SCENARIOS, matching, record
from history_temperature import CACHE as PAST_MONTHS, history_state
from native_inputs import SAMPLE_LAT, SAMPLE_LON, THERMAL
from run_temperature import rnNSE


def temperature(root, case, field):
    path = PAST_MONTHS / f"{field}.npy" if case == "history" else root / case / f"{field}_monthly.npy"
    weather = np.load(path, mmap_mode="r")[:, :, SAMPLE_LAT[:, None], SAMPLE_LON, 0]
    return weather - np.float32(273.15)


def blocks(values, count=5):
    size = len(values) // count * count
    return values[:size].reshape(-1, count, *values.shape[1:]).mean(axis=1)


def predictor(warming, knots):
    offset = warming[:, None] - knots[None]
    # A continuous hinge allows a changing local sensitivity while damping narrow bends.
    bends = .34 * np.logaddexp(0., offset / .34)
    return np.column_stack([np.ones(len(warming)), warming, bends])


def fit(warming, observed, weights, projected, active_regions, area):
    focus = float(np.dot(weights, warming))
    warm, future = warming - focus, projected - focus
    knots = np.quantile(warm, [.33, .68])
    fit = predictor(warm, knots)
    forward = predictor(future, knots)
    shape = observed.shape
    outcomes = observed.reshape(len(warming), -1).astype(np.float64)
    normal = np.einsum("t,ti,tf->if", weights, fit, outcomes, optimize=False)
    cross = np.einsum("t,ti,tj->ij", weights, fit, fit, optimize=False)
    linear = np.linalg.solve(cross[:2, :2] + np.diag([0., .27 ** 2]), normal[:2])
    control = np.einsum("ti,ij->tj", forward[:, :2], linear, optimize=False)
    control = control.reshape(len(projected), *shape[1:]).astype(np.float32)
    results = {"linear": control}
    for name, strength in (("curved", .28), ("pooled-curve", .16)):
        beta = np.linalg.solve(cross + np.diag([0., .28 ** 2, strength ** 2, strength ** 2]), normal)
        coeff = beta[2:].reshape(2, *shape[1:])
        if name == "pooled-curve":
            for r in np.unique(active_regions):
                points = active_regions == r
                mix = area[points] / area[points].sum()
                avg = np.einsum("qmp,p->qm", coeff[:, :, points], mix, optimize=False)
                coeff[:, :, points] = .56 * coeff[:, :, points] + .44 * avg[..., None]
            # Re-estimate the intercept and linear response after shrinking the regional bends.
            adjusted = normal[:2] - np.einsum("ij,jf->if", cross[:2, 2:], beta[2:], optimize=False)
            beta[:2] = np.linalg.solve(cross[:2, :2] + np.diag([0., .27 ** 2]), adjusted)
        curved = np.einsum("ti,ij->tj", forward, beta, optimize=False).reshape(control.shape)
        results[name] = control + .80 * (curved - control).clip(-.7, .7)
    if not all(np.isfinite(value).all() for value in results.values()):
        raise ValueError("A curved temperature response produced non-finite values")
    return results


def measure(prediction, actual, area):
    error = (prediction - actual)[1:-1]
    regular = blocks(error)
    mad = np.sum(np.abs(error) * area, axis=-1).mean()
    rmse = np.sqrt(np.sum(regular ** 2 * area, axis=-1).mean())
    center = np.sqrt(np.sum(error.mean(axis=0) ** 2 * area, axis=-1).mean())
    return {"five_year_rmse_K": float(rmse), "climatology_rmse_K": float(center), "mae_K": float(mad)}


def main():
    started = time.monotonic()
    mask, latitude = rnNSE._decode_mask()
    local = mask[SAMPLE_LAT[:, None], SAMPLE_LON]
    land = local >= 0
    regions = local[land]
    area = np.broadcast_to(np.cos(np.deg2rad(latitude[SAMPLE_LAT]))[:, None], local.shape)[land]
    area /= np.bincount(regions, weights=area)[regions]
    area /= area.sum()
    setups = {name: matching(name, HERE, [0], (), 20, [])[0][0].core for name in TRAIN_SCENARIOS}
    result = {name: {} for name in setups}
    for case, tile in setups.items():
        if case in tile.training or tile.state.holdout_observed is not None:
            raise ValueError("Held-out weather cannot enter the fit")
        available = tile.state.training_years.copy()
        available[-1] = False
        warm = [blocks(history_state(tile.root)),
                *(blocks(tile.state.training[name][available]) for name in tile.training)]
        age = len(warm[0])
        past = .87 * np.exp2((np.arange(age) - age + 1) * 5. / 30.)
        weights = np.r_[past, np.ones(sum(len(x) for x in warm[1:]))]
        weights /= weights.sum()
        for field in THERMAL:
            local = [blocks(temperature(tile.root, "history", field)[:, :, land]),
                     *(blocks(temperature(tile.root, name, field)[available][:, :, land]) for name in tile.training)]
            prediction = fit(np.concatenate(warm), np.concatenate(local), weights, tile.state.projected, regions, area)
            actual = temperature(tile.root, case, field)[:, :, land]
            result[case][field] = {name: measure(value, actual, area) for name, value in prediction.items()}
            print(case, field, result[case][field], flush=True)
    aggregate = {name: {key: fmean(value[name][key] for fields in result.values() for value in fields.values())
                       for key in result["ssp126"]["tas"][name]}
                 for name in result["ssp126"]["tas"]}
    record(HERE / "thermal-curve-screen.json", {"scope": "Monthly-temperature surrogate. No annual forecast used.",
                                               "aggregate": aggregate, "folds": result,
                                               "sample_land_cells": int(land.sum()), "seconds": time.monotonic() - started})
    print(aggregate)


if __name__ == "__main__":
    main()
