"""Estimate temperature-distribution differences at equal warming along different forcing paths."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

from regional_temperature import ANCHORS
from weather_quantiles import HISTORY
from weather_statistics import FUTURE, PAST

PATHWAY = "warming-path-distribution"
SHAPE = "seasonal-spread-and-tail"
SUPPORTED = "support-weighted-distribution"
ROBUST = "agreement-weighted-distribution"
CROSSINGS = "independent-thresholds-and-tail"
SPELLS = "cold-spell-distribution"
EXTENSIONS = (PATHWAY, SHAPE, SUPPORTED, ROBUST, CROSSINGS, SPELLS)


def memory(series):
    """Summarize the lag between current global temperature and its historical moving level."""
    outputs = []
    for years in (9.0, 26.0):
        keep = np.exp(-1.0 / years)
        smooth, _ = lfilter([1.0 - keep], [1.0, -keep], series, zi=[keep * series[0]])
        outputs.append(smooth)
    return np.column_stack((series - outputs[0], outputs[0] - outputs[1]))


def pathway_predictors(tile, panel):
    with np.load(tile.root / "native-historical-gmst.npz", allow_pickle=False) as weather:
        years = weather["years"]
        history = gaussian_filter1d(weather["temperature"], 3.0, mode="nearest").astype(np.float64)
    indices = np.searchsorted(years, PAST)
    np.testing.assert_array_equal(years[indices], PAST)
    if int(years[-1]) != int(FUTURE[0]) - 1:
        raise ValueError("The forcing memories need the published historical boundary")
    training = []
    for case in (*tile.training, HISTORY):
        if case == HISTORY:
            observed = memory(history)[indices]
        else:
            combined = np.r_[history, tile.state.training[case]]
            observed = memory(combined)[len(history) :]
        training.extend(observed[years].mean(axis=0) for years in panel.periods[case])
    expected = memory(np.r_[history, tile.state.projected])[len(history) :]
    return np.stack(training), expected[ANCHORS]


def learn_pathway(tile, panel, weights, residual, project, stable, prior):
    """Adjust the fitted percentiles for regional responses to the lagged warming trajectory."""
    climates = panel.climate.astype(np.float64)
    training, expected = pathway_predictors(tile, panel)
    center = prior @ training
    x = climates - prior @ climates
    drift = np.einsum("t,tf->f", prior * x, training - center, optimize=False) / (prior @ (x * x) + 0.08)
    training = training - center - x[:, None] * drift
    expected = expected - center - (tile.state.projected[ANCHORS] - prior @ climates)[:, None] * drift
    scale = np.maximum(np.sqrt(np.einsum("t,tf,tf->f", prior, training, training)), 0.10)
    training /= scale
    expected /= scale
    covariance = np.einsum("t,ti,tj->ij", prior, training, training, optimize=False)
    covariance += np.diag([0.52, 0.62])
    rhs = np.einsum("t,tf,tmcq->fmcq", prior, training, residual, optimize=False)
    response = np.linalg.solve(covariance, rhs.reshape(training.shape[1], -1)).reshape(rhs.shape)
    response = gaussian_filter1d(response, 0.55, axis=1, mode="wrap")
    analogue_memory = weights @ training
    delta = np.einsum("af,fmcq->amcq", (expected - analogue_memory).clip(-2.3, 2.3), response, optimize=False)
    window = np.maximum(float(np.std(climates)), 0.24)
    overlap = np.exp(-0.5 * (abs(weights @ climates - tile.state.projected[ANCHORS]) / window) ** 2)
    level = (0.50 * project + 0.50 * stable) + overlap[:, None, None, None] * 0.76 * delta.clip(-1.25, 1.25)
    return level.astype(np.float32)
