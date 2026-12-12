"""Fit the archived stationary seasonal temperature bias on the native grid."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from rain_donors import HERE
from screen_thermal_curve import PAST_MONTHS, blocks, predictor
from history_temperature import history_state
from native_inputs import SAMPLE_LAT, SAMPLE_LON, THERMAL
from run_threshold_weather import TEST_SCENARIO, TRAIN_SCENARIOS, digest, matching, read, record, region_grid

SOURCE = HERE / "curve-validation"
NORMAL = .82


@dataclass(frozen=True)
class Design:
    basis: np.ndarray
    forward: np.ndarray
    weights: np.ndarray
    normal: np.ndarray
    linear: np.ndarray
    curved: np.ndarray
    years: tuple


def design(tile):
    if tile.target in tile.training or tile.state.holdout_observed is not None:
        raise ValueError("Held-out weather cannot enter the seasonal mean calibration")
    active = tile.state.training_years.copy()
    active[-1] = False
    years = (slice(None), *(active for _ in tile.training))
    climates = tuple(map(blocks, (history_state(tile.root),
                                  *(tile.state.training[name][active] for name in tile.training))))
    future_length = sum(len(values) for values in climates[1:])
    steps = np.arange(len(climates[0]))
    age = .87 * np.exp2((steps - len(steps) + 1) * 5. / 30.)
    weight = np.r_[age, np.ones(future_length)]
    weight /= weight.sum()
    state = np.concatenate(climates)
    center = float(np.dot(weight, state))
    anomaly = state - center
    knots = np.quantile(anomaly, [.33, .68])
    base = predictor(anomaly, knots)
    forward = predictor(tile.state.projected - center, knots)
    matrix = np.einsum("t,ti,tj->ij", weight, base, base, optimize=False)
    reduced = matrix[:2, :2] + np.diag([0., .27 ** 2])
    expanded = matrix + np.diag([0., .28 ** 2, .16 ** 2, .16 ** 2])
    return Design(base, forward, weight, matrix, reduced, expanded, years)


def fields(tile, field, parameters, rows, columns):
    data = []
    for case, valid in zip(("history", *tile.training), parameters.years, strict=True):
        path = PAST_MONTHS / f"{field}.npy" if case == "history" else tile.root / case / f"{field}_monthly.npy"
        actual = np.load(path, mmap_mode="r")[:, :, rows[:, None], columns, 0]
        data.append(blocks((actual - np.float32(273.15))[valid]))
    observed = np.concatenate(data).reshape(len(parameters.basis), -1).astype(np.float64)
    return np.einsum("t,ti,tf->if", parameters.weights, parameters.basis, observed, optimize=False)


def regional_coefficients(tile, field, parameters, regions, area):
    rows, cols = SAMPLE_LAT, SAMPLE_LON
    sample = fields(tile, field, parameters, rows, cols)
    coeff = np.linalg.solve(parameters.curved, sample)[2:].reshape(2, 12, -1)
    keys = regions[rows[:, None], cols].ravel()
    weight = area[rows[:, None], cols].ravel()
    result = np.zeros((keys.max() + 1, 2, 12), dtype=np.float64)
    present = np.unique(keys)
    for region in present:
        cell = keys == region
        pool = weight[cell] / weight[cell].sum()
        result[region] = np.einsum("qmp,p->qm", coeff[:, :, cell], pool, optimize=False)
    if not np.array_equal(present, np.unique(regions)):
        raise ValueError("Some calibration regions are not represented in the pinned sample")
    return result


def stationary(normal, parameters, regional):
    cells = regional.shape[0]
    linear = np.linalg.solve(parameters.linear, normal[:2])
    raw = np.linalg.solve(parameters.curved, normal)[2:].reshape(2, 12, cells)
    bends = (.56 * raw + .44 * regional.transpose(1, 2, 0)).reshape(2, -1)
    residual = normal[:2] - np.einsum("ij,jf->if", parameters.normal[:2, 2:], bends, optimize=False)
    coefficients = np.concatenate([np.linalg.solve(parameters.linear, residual), bends])
    dates = parameters.forward[1:-1]
    control = np.einsum("ti,ij->tj", dates[:, :2], linear, optimize=False).astype(np.float32)
    curved = np.einsum("ti,ij->tj", dates, coefficients, optimize=False)
    candidate = control + .80 * (curved - control).clip(-.7, .7)
    delta = (candidate - control).astype(np.float32).mean(axis=0, dtype=np.float64)
    return delta.astype(np.float32).reshape(12, cells)


def fit_native(tile, output):
    root, area = region_grid()
    parameters = design(tile)
    all_longitudes = np.arange(root.shape[1])
    result = {}
    for field in THERMAL:
        prior = regional_coefficients(tile, field, parameters, root, area)
        bias = np.empty((12, *root.shape), dtype=np.float32)
        for start in range(0, root.shape[0], 6):
            rows = np.arange(start, min(start + 6, root.shape[0]))
            codes = root[rows]
            normal = fields(tile, field, parameters, rows, all_longitudes)
            bias[:, rows] = stationary(normal, parameters, prior[codes.ravel()]).reshape(12, *codes.shape)
        if not np.isfinite(bias).all() or np.max(abs(bias)) > .57:
            raise ValueError(f"Invalid seasonal mean bias for {field}")
        result[field] = bias
    path = output / f"{tile.target}-seasonal-bias.npz"
    pending = path.with_suffix(".pending.npz")
    with pending.open("wb") as handle:
        np.savez(handle, **result)
    pending.replace(path)
    return path, result


def cached_bias(tile, source):
    with np.load(source, allow_pickle=False) as fitted:
        if tile.validation:
            rows = np.searchsorted(SAMPLE_LAT, tile.latitude_slots)
            cols = np.searchsorted(SAMPLE_LON, tile.longitude_slots)
            np.testing.assert_array_equal(SAMPLE_LAT[rows], tile.latitude_slots)
            np.testing.assert_array_equal(SAMPLE_LON[cols], tile.longitude_slots)
            offsets = {
                field: fitted[field].reshape(86, 12, len(SAMPLE_LAT), len(SAMPLE_LON))[1:-1].mean(
                    axis=0, dtype=np.float64).astype(np.float32)
                for field in THERMAL
            }
        else:
            rows, cols = tile.latitude_slots, tile.longitude_slots
            offsets = {field: fitted[field] for field in THERMAL}
    return {field: values[:, rows[:, None], cols] for field, values in offsets.items()}


def full_months(offset):
    return np.broadcast_to(offset, (86, *offset.shape)).reshape(86 * 12, *offset.shape[1:])


def prepare(case, output):
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    jobs, config = matching(case, output, [0], (), 85, [])
    tile = jobs[0].core
    paths = ("seasonal_bias_native.py", "screen_thermal_curve.py", "curve_adjustments.py")
    path, values = fit_native(tile, output)
    errors = {}
    if case != TEST_SCENARIO:
        old = SOURCE / case / f"{case}-monthly-curvature.npz"
        fit = read(old.parent / "configuration.json")
        if digest(old) != fit["monthly_curve_sha256"]:
            raise ValueError("The archived paired forecast coefficients have changed")
        with np.load(old, allow_pickle=False) as archive:
            for field in THERMAL:
                expected = archive[field].reshape(86, 12, len(SAMPLE_LAT), len(SAMPLE_LON))[1:-1].mean(
                    axis=0, dtype=np.float64).astype(np.float32)
                prediction = values[field][:, SAMPLE_LAT[:, None], SAMPLE_LON]
                np.testing.assert_allclose(prediction, expected, atol=1.e-6, rtol=0.)
                errors[field] = float(abs(prediction - expected).max())
    receipt = {"scenario": case, "training": list(tile.training), "release": config["release"],
               "filename": path.name, "sha256": digest(path), "sources": {name: digest(HERE / name) for name in paths},
               "sample_replay_max_K": errors, "elapsed_seconds": time.monotonic() - started}
    record(output / f"{case}-seasonal-bias.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(TEST_SCENARIO, *TRAIN_SCENARIOS), default=TEST_SCENARIO)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.case, args.out), flush=True)
