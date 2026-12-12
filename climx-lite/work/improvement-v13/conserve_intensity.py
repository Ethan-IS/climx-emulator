"""Match the generated wet-day mean to training data in physical rain units."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from spell_weather import CACHE, HISTORY, QUANTILES, RAIN_SCALE
from calibrate_daily import climate_fit
from calibrate_spells import wet_excess
from recent_rain import historical_prior, history_weights, project
from seasonal_rain import staged

LABEL = "stateful-conserved-intensity"


def expected_wet_excess(curves, cutoffs):
    # Integrate a piecewise log-linear quantile curve over the wet portion.
    lower = np.maximum(QUANTILES[:-1], cutoffs[..., None])
    width = np.maximum(QUANTILES[1:] - lower, 0.)
    interpolation = (lower - QUANTILES[:-1]) / np.diff(QUANTILES)
    change = np.diff(curves, axis=-1)
    start = curves[..., :-1] + interpolation.clip(0., 1.) * change
    end = curves[..., 1:]
    step = end - start
    multiplier = np.ones_like(step)
    np.divide(np.expm1(step), step, where=step >= 1.e-6, out=multiplier)
    averages = np.exp(start) * multiplier
    values = np.maximum((averages - 1.) * RAIN_SCALE - 1., 0.)
    tail = .001 * np.maximum(np.expm1(curves[..., -1]) * RAIN_SCALE - 1., 0.)
    return (np.sum(width * values, axis=-1) + tail) / np.maximum(1. - cutoffs, .001)


def fit_intensity(tile, climate):
    learned = climate_fit(tile.state, tile.training)
    training = np.concatenate([staged(tile, case, "monthly")[0] for case in tile.training])
    weights = .78 * learned.kernel + .22 / len(training)
    previous, _ = staged(tile, HISTORY, "monthly")
    history = np.load(CACHE / HISTORY / "climate.npy")
    similarity, share = history_weights(history, tile.state.projected)
    predicted = historical_prior(project(weights, training), previous, similarity, share)
    target = wet_excess(predicted).reshape(86 * 12, -1).T
    expected = expected_wet_excess(climate.target_q, climate.target_cut)
    scale = ((target + .5) / (expected + .5)).clip(.64, 1.56)[..., None]
    rain = np.expm1(climate.target_q) * RAIN_SCALE
    correction = (scale - 1.) * np.maximum(rain - 1., 0.)
    corrected = np.log1p((rain + correction) / RAIN_SCALE)
    if not np.isfinite(corrected).all():
        raise ValueError(f"Non-finite projected intensity for {tile.target}")
    return replace(climate, target_q=np.ascontiguousarray(corrected, dtype=np.float32))
