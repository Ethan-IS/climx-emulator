"""Test whether a warming-dependent thermal persistence response transfers between scenarios."""
from pathlib import Path

import numpy as np

from seasonal_response import (
    CYCLE, HERE, MONTHS, MONTH_HIGH, MONTH_LOW, MONTH_MIX, YEARS,
)
from run_temperature import NATIVE_STAGE, TRAIN_SCENARIOS, matched_jobs, rnNSE, write_json
from native_inputs import DAYS_IN_MONTH, SAMPLE_LAT, SAMPLE_LON

FIELDS = ("tasmin", "tasmax")
FEATURES = ("one_day_correlation", "five_day_correlation", "six_day_extreme_window")
STEPS = len(YEARS) - 1
SEASONS = ((MONTHS + 1) % 12) // 3
MONTH_START = np.r_[0, np.cumsum(DAYS_IN_MONTH)[:-1]]
DECADES = list(range(0, STEPS, 10))


def measurements(case, field):
    file = NATIVE_STAGE / case / f"{field}_truth.npy"
    predictor = np.load(file, mmap_mode="r")[:STEPS * CYCLE].reshape(STEPS, CYCLE, len(SAMPLE_LAT), len(SAMPLE_LON))
    output = np.zeros((STEPS, 4, len(SAMPLE_LAT), len(SAMPLE_LON), len(FEATURES)), dtype=np.float32)
    direction = 1. if field == "tasmax" else -1.
    for start in range(0, STEPS, 5):
        use = slice(start, start + 5)
        observed = np.asarray(predictor[use])
        month = np.add.reduceat(observed, MONTH_START, axis=1) / DAYS_IN_MONTH[None, :, None, None]
        linear = month[:, MONTH_LOW] + MONTH_MIX[None, :, None, None] * (month[:, MONTH_HIGH] - month[:, MONTH_LOW])
        anomaly = (direction * (observed - linear)).astype(np.float32)
        for season in range(4):
            day = np.where(SEASONS == season)[0]
            spread = np.mean(anomaly[:, day] ** 2, axis=1)
            for k, lag in enumerate((1, 5)):
                valid = day[(day >= lag) & (SEASONS[np.maximum(day - lag, 0)] == season)]
                a, b = anomaly[:, valid], anomaly[:, valid - lag]
                mass = np.sqrt(np.mean(a * a, axis=1) * np.mean(b * b, axis=1))
                output[use, season, :, :, k] = np.mean(a * b, axis=1) / mass.clip(.01)
            windows = day[(day >= 5) & (SEASONS[np.maximum(day - 5, 0)] == season)]
            minimum = np.minimum.reduce([anomaly[:, windows - lag] for lag in range(6)])
            smooth = np.sqrt(spread)[:, None] * 1.25
            output[use, season, :, :, 2] = np.mean(minimum > smooth, axis=1)
    return output


def slope(signal, observed):
    x = signal.astype(np.float32) - np.float32(signal.mean())
    return np.einsum("t,t...->...", x, observed, optimize=False) / (x @ x + .38 ** 2 * len(x))


def decade(values):
    return np.stack([values[year:year + 10].mean(axis=0) for year in DECADES])


def metrics(truth, forecast, weights):
    delta = truth - forecast
    mae = np.mean(np.square(delta), axis=(0, 1))
    return np.sqrt(np.sum(weights[..., None] * mae, axis=(0, 1)))


def main():
    land_mask, native_lats = rnNSE._decode_mask()
    land = land_mask[SAMPLE_LAT[:, None], SAMPLE_LON]
    metric_weights = np.cos(np.deg2rad(native_lats[SAMPLE_LAT]))[:, None] * np.ones((1, len(SAMPLE_LON)))
    metric_weights[land < 0] = 0.
    for region in np.unique(land[land >= 0]):
        index = land == region
        metric_weights[index] /= metric_weights[index].sum()
    metric_weights /= metric_weights.sum()
    result = {case: {} for case in TRAIN_SCENARIOS}
    states = {}
    for case in TRAIN_SCENARIOS:
        jobs, _ = matched_jobs(case, HERE, rows=[0])
        states[case] = jobs[0].core.state
    for field in FIELDS:
        observations = {case: measurements(case, field) for case in TRAIN_SCENARIOS}
        for holdout, entry in result.items():
            state = states[holdout]
            training = tuple(case for case in TRAIN_SCENARIOS if case != holdout)
            models = [state.training[case][:STEPS] for case in training]
            warm = np.concatenate(models)
            sample = np.concatenate([observations[case] for case in training])
            fit = slope(warm, sample)
            local = np.stack([slope(x, observations[case]) for case, x in zip(training, models, strict=True)])
            # The warming effect must agree across the permitted scenarios to get full weight.
            agreement = np.abs(local.sum(axis=0)) / (np.abs(local).sum(axis=0) + .0001)
            one = sample.mean(axis=0)
            base = np.broadcast_to(one, observations[holdout].shape)
            proj = (state.projected[:STEPS] - warm.mean())[:, None, None, None, None]
            alternative = base + proj * fit
            supported = base + proj * fit * agreement
            values = {}
            for name, prediction in (("stationary", base), ("warming_response", alternative),
                                     ("agreement_shrunk_response", supported)):
                scores = metrics(decade(observations[holdout]), decade(prediction), metric_weights)
                values[name] = dict(zip(FEATURES, scores.tolist(), strict=True))
            entry[field] = values
            print(holdout, field, values, flush=True)
    write_json(HERE / "thermal-persistence-screen.json", {
        "metric": "Area-weighted RMSE of 10-year seasonal weather dependence summaries, not leaderboard nNSE",
        "holdouts": result,
    })


if __name__ == "__main__":
    main()
