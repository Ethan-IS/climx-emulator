"""Learn seasonal daily-temperature location from cross-scenario forcing contrasts."""

from dataclasses import dataclass

import numpy as np

from history_temperature import CACHE as MONTHLY_HISTORY, history_state
from regional_temperature import ANCHORS, START_MONTHS

YEARS = 86
BLOCK = 7
FUTURE = slice(1, -1)
PAST_BLOCKS = 7

# Separate long-term location from any change in the forced response.
THERMAL_MODES = {
    "seasonal-location": (0.90, 0.00),
    "paired-forcing-response": (0.85, 0.80),
    "paired-forcing-conservative": (0.55, 0.35),
}


def blocks(values):
    length = len(values) // BLOCK
    return values.reshape(length, BLOCK, *values.shape[1:]).mean(axis=1, dtype=np.float64)


def design(temperature, center):
    relative = temperature - center
    hinge = .48 * np.logaddexp(0., relative / .48)
    return np.stack((np.ones_like(relative), relative, hinge), axis=-1)


@dataclass(frozen=True)
class LocalResponse:
    projection: np.ndarray
    coefficients: np.ndarray
    climate: np.ndarray


def temperature_response(tile, past_blocks=PAST_BLOCKS):
    """Estimate a common response using levels and paired, same-period SSP differences."""
    if tile.target in tile.training or tile.state.holdout_observed is not None:
        raise ValueError("Held-out weather is not a fitting input")
    if not tile.state.training_years[FUTURE].all():
        raise ValueError("Incomplete permitted climate input")
    prior = blocks(history_state(tile.root)[-BLOCK * past_blocks:])
    future = np.stack([blocks(tile.state.training[case][FUTURE]) for case in tile.training])
    center = float(np.mean(future))
    archive = design(prior, center)
    scenarios = design(future, center)
    same_year = scenarios - scenarios.mean(axis=0, keepdims=True)
    weight = np.exp2(np.arange(1 - len(prior), 1) * BLOCK / 30.) * .98
    fit = np.concatenate((archive, scenarios.reshape(-1, 3), same_year.reshape(-1, 3)))
    weights = np.r_[weight, np.ones(future.size), np.full(future.size, 1.6)]
    normal = fit.T * weights
    regularization = weights.sum() * np.diag([0., .085 ** 2, .20 ** 2])
    coefficients = np.linalg.solve(normal @ fit + regularization, normal)
    path = np.asarray(tile.state.projected, dtype=np.float64)
    return LocalResponse(design(path, center), coefficients, path)


def read_months(tile, field, case):
    if case == "history":
        source = MONTHLY_HISTORY / f"{field}.npy"
        dates = slice(-BLOCK * PAST_BLOCKS, None)
    else:
        source = tile.root / case / f"{field}_monthly.npy"
        dates = FUTURE
    raw = np.load(source, mmap_mode="r")
    return raw[dates, :, tile.latitude_slots[:, None], tile.longitude_slots, 0]


def predict(response, observed, shape):
    flat = observed.reshape(len(observed), -1)
    beta = np.einsum("pt,tf->pf", response.coefficients, flat, optimize=False)
    return np.einsum("tp,pf->tf", response.projection, beta, optimize=False).reshape(YEARS, *shape)


def expected_months(tile, field, response):
    history = blocks(read_months(tile, field, "history"))
    future = np.stack([blocks(read_months(tile, field, case)) for case in tile.training])
    contrasts = future - future.mean(axis=0, keepdims=True)
    shape = history.shape[1:]
    data = np.concatenate((history, future.reshape(-1, *shape), contrasts.reshape(-1, *shape)))
    project = predict(response, data, shape)
    if not np.isfinite(project).all() or not (150 < project.min() <= project.max() < 350):
        raise ValueError(f"Invalid fitted {field} temperature")
    return project


def anchor_sum(values):
    """Reduce an unweighted batch of daily ensemble members to monthly location."""
    totals = np.add.reduceat(values, START_MONTHS, axis=1, dtype=np.float64).sum(axis=0)
    count = np.diff(np.r_[START_MONTHS, values.shape[1]])
    return (totals / count[:, None, None]).reshape(len(ANCHORS), 12, *values.shape[2:])


def correction(target, simulated, climate, modes):
    """Use smooth location and response terms rather than matching noisy weather years."""
    delta = target[ANCHORS] - simulated
    future_path = climate[FUTURE]
    center = .5 * (future_path.min() + future_path.max())
    warm = climate - center
    phase = warm[ANCHORS]
    mean = delta.mean(axis=0)
    dev = phase - phase.mean()
    beta = np.einsum("t,tmij->mij", dev, delta) / (dev @ dev + .30 ** 2 * len(dev))
    level = mean - phase.mean() * beta
    # Adjacent seasons share a climate response while retaining local shoulders.
    level = .78 * level + .11 * (np.roll(level, 1, axis=0) + np.roll(level, -1, axis=0))
    beta = .76 * beta + .12 * (np.roll(beta, 1, axis=0) + np.roll(beta, -1, axis=0))
    warming = warm[:, None, None, None] * beta.clip(-.65, .65)
    start = np.clip(np.arange(YEARS) / 4., 0., 1.)[:, None, None, None]
    modes = {mode: (start * (a * level.clip(-1.15, 1.15) + b * warming.clip(-.85, .85)))
                   .clip(-1.30, 1.30).reshape(YEARS * 12, *level.shape[1:]).astype(np.float32)
             for mode in modes for a, b in (THERMAL_MODES[mode],)}
    return modes
