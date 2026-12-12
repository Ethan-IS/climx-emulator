"""Screen paired-scenario forcing responses against observed monthly temperature."""
from __future__ import annotations

import time

import numpy as np
from scipy.ndimage import gaussian_filter1d

from weather_quantiles import HERE
from climx_analog import causal_smooth, rnNSE
from history_temperature import CACHE, FIRST_YEAR, LAST_YEAR, history_state, weighted_fit
from native_inputs import SAMPLE_LAT, SAMPLE_LON, THERMAL
from prepare_v7 import region_grid
from rain_aerosol import aerosol
from rain_spells import seasons
from run_v11 import TRAIN_SCENARIOS, checked_inputs, write_json

MONTHS = seasons(np.arange(12))
PERIODS = tuple(slice(start, min(start + 10, 86)) for start in range(1, 86, 10))


def monthly(root, name, field):
    path = CACHE / f"{field}.npy" if name == "history" else root / name / f"{field}_monthly.npy"
    return np.load(path, mmap_mode="r")[..., 0][:, :, SAMPLE_LAT[:, None], SAMPLE_LON]


def forcing(gmst, previous, emissions):
    full = np.r_[previous, gmst]
    response = (full - causal_smooth(full, 17.))[-len(gmst):]
    by_month = np.take(emissions, MONTHS, axis=1)
    sulfur = by_month[..., 2]
    carbon = .5 * by_month[..., :2].sum(axis=-1)
    warming = np.broadcast_to(response[:, None, None], sulfur.shape)
    return np.stack((warming, sulfur, carbon), axis=-1)


def linear_design(climate):
    scale = (np.arange(len(climate), dtype=np.float64) - .5 * (len(climate) - 1)) / 35.
    return np.stack((np.ones_like(climate), climate - 285., scale), axis=1)


def effects(tile, history, y, aerosol_maps, zones):
    names = (*tile.training, tile.target)
    climates = {name: tile.state.training[name] for name in tile.training}
    climates[tile.target] = tile.state.projected
    features = {name: forcing(climates[name], history, aerosol_maps[name]) for name in names}
    temperature = {name: linear_design(climates[name]) for name in names}
    design = np.concatenate([temperature[name] for name in tile.training])
    regularization = .18 * len(climates[tile.target])
    fitted = {}
    for width, mode in ((1, "warming-inertia"), (3, "warming-inertia-and-aerosol")):
        terms = np.concatenate([features[name][..., :width] for name in tile.training])
        active = terms.shape[1:]
        pooled = terms.reshape(len(terms), -1)
        coefficients = np.linalg.lstsq(design, pooled, rcond=1.e-8)[0]
        regression = np.einsum("tp,pf->tf", design, coefficients, optimize=False)
        error = (pooled - regression).reshape(terms.shape)
        target = features[tile.target][..., :width].reshape(len(climates[tile.target]), -1)
        regression = np.einsum("tp,pf->tf", temperature[tile.target], coefficients, optimize=False)
        target = (target - regression).reshape(-1, *active)
        paired = gaussian_filter1d(error[:len(target)] - error[len(target):], 2.8, axis=0, mode="nearest")
        spread = np.maximum(np.sqrt(np.mean(paired ** 2, axis=0)), .08)
        standardized = paired / spread
        prediction = (target / spread).clip(-3., 3.)
        output = np.zeros_like(y, dtype=np.float32)
        for month in range(len(MONTHS)):
            for group in np.unique(zones):
                cells = zones == group
                x = standardized[:, month, group]
                observed = y[:, month, cells]
                gram = np.einsum("ti,tj->ij", x, x, optimize=False) + np.eye(width) * regularization
                local = np.linalg.solve(gram, np.einsum("ti,tc->ic", x, observed, optimize=False))
                coefficients = .77 * local + .23 * local.mean(axis=1, keepdims=True)
                signal = np.einsum("ti,ic->tc", prediction[:, month, group], coefficients, optimize=False)
                output[:, month, cells] = signal.clip(-.9, .9)
        if not np.isfinite(output).all():
            raise ValueError(f"Non-finite warming response for {tile.target}")
        fitted[mode] = output
    return fitted


def measure(forecast, truth, weights):
    difference = forecast[1:] - truth[1:]
    decades = np.stack([(forecast[period] - truth[period]).mean(axis=0) for period in PERIODS])
    return {
        "climatology_rmse_kelvin": float(np.sqrt(np.sum(np.square(difference.mean(axis=0)) * weights, axis=-1).mean())),
        "decadal_rmse_kelvin": float(np.sqrt(np.sum(np.square(decades) * weights, axis=-1).mean())),
    }


def main():
    started = time.monotonic()
    region_mask, latitude = rnNSE._decode_mask()
    mask = region_mask[SAMPLE_LAT[:, None], SAMPLE_LON]
    cells = mask >= 0
    groups = region_grid()[0][SAMPLE_LAT[:, None], SAMPLE_LON][cells]
    area = np.broadcast_to(np.cos(np.deg2rad(latitude[SAMPLE_LAT]))[:, None], mask.shape)[cells]
    weights = area / np.bincount(mask[cells], weights=area)[mask[cells]]
    weights /= weights.sum()
    jobs = {name: checked_inputs(name, HERE, [0])[0][0].core for name in TRAIN_SCENARIOS}
    root = next(iter(jobs.values())).root
    history_climate = history_state(root)
    history_weight = .95 * np.exp2(np.arange(FIRST_YEAR - LAST_YEAR, 1, dtype=np.float32) / 30.)
    aerosol_maps = {name: aerosol(name) for name in TRAIN_SCENARIOS}
    results = {name: {} for name in TRAIN_SCENARIOS}
    for field in THERMAL:
        archive = monthly(root, "history", field)[:, :, cells][..., None]
        for name, tile in jobs.items():
            if name in tile.training or tile.state.holdout_observed is not None:
                raise ValueError("Held-out temperature cannot enter the forcing fit")
            weather = [monthly(root, case, field)[:, :, cells][..., None] for case in tile.training]
            projected = tile.state.projected.astype(np.float32)
            climates = [tile.state.training[case].astype(np.float32) for case in tile.training]
            data = np.concatenate([archive, *weather])
            fit = weighted_fit(np.concatenate([history_climate, *climates]), data,
                               np.r_[history_weight, np.ones(sum(map(len, climates)), dtype=np.float32)])
            base = fit(projected)[..., 0]
            first, second = (actual - fit(climate) for actual, climate in zip(weather, climates, strict=True))
            paired = gaussian_filter1d((first - second)[..., 0], 2.8, axis=0, mode="nearest")
            fits = effects(tile, history_climate, paired, aerosol_maps, groups)
            truth = monthly(root, name, field)[:, :, cells]
            results[name][field] = {mode: measure(prediction, truth, weights) for mode, prediction in
                                    (("warming", base), *((mode, base + shift) for mode, shift in fits.items()))}
            print(name, field, results[name][field], flush=True)
    write_json(HERE / "forced-pattern-screen.json", {
        "scope": "Equal-AR6 area-weighted monthly temperature RMSE on 1746 native land cells",
        "years": [2016, 2100], "scores": results, "seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    main()
