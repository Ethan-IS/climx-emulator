"""Apply the V15 seasonal bias as the forced climate departs from historical variability."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d

from history_temperature import history_state

TRANSITION = "warming-transition"
SLOW_TRANSITION = "gradual-warming-transition"
TAIL_TRANSITION = "percentile-protected-transition"
MODES = (TRANSITION, SLOW_TRANSITION, TAIL_TRANSITION)


@dataclass(frozen=True)
class Transition:
    influence: np.ndarray
    last_changed_year: int

    def for_day(self, years: np.ndarray) -> np.ndarray:
        return self.influence[years]


def fit(tile, confidence, mode):
    if mode not in MODES:
        raise ValueError(f"Unknown temperature transition {mode}")
    if tile.target in tile.training or tile.state.holdout_observed is not None:
        raise ValueError("Held-out weather cannot enter the warming transition")
    series = history_state(tile.root)
    variability = max(float(np.std(series - gaussian_filter1d(series, 7., mode="nearest"))), .035)
    climate = gaussian_filter1d(tile.state.projected.astype(np.float64), 2., mode="nearest")
    departure = np.maximum.accumulate(np.maximum(climate - climate[:5].mean(), 0.))
    start, end = (3.8, 8.6) if mode == SLOW_TRANSITION else (2.2, 7.4)
    position = np.clip((departure / variability - start) / (end - start), 0., 1.)
    influence = (confidence * (1. - position ** 2 * (3. - 2. * position))).astype(np.float32)
    influence[0] = 0.  # The independent historical initialization supplies 2015.
    changed = np.flatnonzero(influence > 0.)
    last = int(changed[-1]) if len(changed) else 0
    return Transition(influence, last)


@njit(cache=True)
def protect_percentile(original, adjusted, mean, threshold, day_of_year, influence, lower):
    """Retain more of the original daily value near a historical percentile while the bias emerges."""
    output = np.empty_like(adjusted)
    for member in range(adjusted.shape[0]):
        for date in range(adjusted.shape[1]):
            strength = np.float32(.75) * influence[date]
            for cell in range(adjusted.shape[2]):
                value = adjusted[member, date, cell]
                if strength > 0.:
                    start = original[member, date, cell]
                    distance = abs(start - threshold[day_of_year[date], cell])
                    if distance < 2.5:
                        value += (start - value) * strength * (1. - distance / 2.5)
                        midpoint = mean[member, date, cell]
                        value = min(value, midpoint) if lower else max(value, midpoint)
                output[member, date, cell] = value
    return output
