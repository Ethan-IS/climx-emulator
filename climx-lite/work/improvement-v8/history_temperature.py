"""Learn the change in local temperature response from historical training years."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from prepare_v8 import CACHE, FIELDS, FIRST_YEAR, LAST_YEAR
from calibrate_daily import climate_fit
from calibrate_v5 import continuous_response
from future_model import monthly_tile


MODES = ("historical-pattern", "historical-cool")


@dataclass(frozen=True)
class Fit:
    center: np.ndarray
    slope: np.ndarray
    pivot: float

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return self.center + self.slope * (values - self.pivot)[:, None, None, None]


def weighted_fit(state: np.ndarray, weather: np.ndarray, weights: np.ndarray) -> Fit:
    weights = (weights / weights.sum()).astype(np.float32)
    average = float(weights @ state)
    dev = state - np.float32(average)
    denominator = float(weights @ (dev * dev) + .27 ** 2)
    center = np.einsum("t,tmij->mij", weights, weather, optimize=False)
    slope = np.einsum("t,tmij->mij", weights * dev / denominator, weather - center, optimize=False)
    slope = .80 * slope + .10 * (np.roll(slope, 1, axis=0) + np.roll(slope, -1, axis=0))
    return Fit(center, slope.clip(-1.5, 6.), average)


def history_state(root) -> np.ndarray:
    with np.load(root / "native-historical-gmst.npz") as values:
        present = (values["years"] >= FIRST_YEAR) & (values["years"] <= LAST_YEAR)
        np.testing.assert_array_equal(values["years"][present], np.arange(FIRST_YEAR, LAST_YEAR + 1))
        annual = values["temperature"]
        return gaussian_filter1d(annual, 3, mode="nearest")[present].astype(np.float32)


def changes(tile, field: str) -> tuple[np.ndarray, np.ndarray]:
    years = tile.state.training_years
    climate = tile.state
    before = np.concatenate([climate.training[case][years] for case in tile.training]).astype(np.float32)
    forecast = climate.projected.astype(np.float32)
    if len(before) < 20:
        raise ValueError("Too few scenario years to estimate a temperature response")
    previous = history_state(tile.root)
    data = monthly_tile(tile.root, tile.training, field, tile.latitude_slots, tile.longitude_slots, years)[..., 0]
    source = np.load(CACHE / f"{field}.npy", mmap_mode="r")
    history = source[:, :, tile.latitude_slots[:, None], tile.longitude_slots, 0]
    if not np.isfinite(data).all() or not np.isfinite(history).all():
        raise ValueError(f"Non-finite monthly climate data for {field}")
    history_weights = (.95 * np.exp2(np.arange(FIRST_YEAR - LAST_YEAR, 1, dtype=np.float32) / 30.)).astype(np.float32)
    baseline = weighted_fit(before, data, np.ones(len(before), dtype=np.float32))
    expanded = weighted_fit(np.r_[before, previous], np.concatenate([data, history]),
                            np.r_[np.ones(len(before), dtype=np.float32), history_weights])
    original = baseline(forecast)
    difference = expanded(forecast) - original
    cool = np.clip((float(np.quantile(before, .55)) + .28 - forecast) / 1.02, .08, 1.)
    # The historical addition has the most direct support towards the cooler side of the scenario data.
    cred = (.18 + .82 * cool)[:, None, None, None]
    return difference.clip(-.80, .80), cred


def daily_shifts(tile) -> dict[str, dict[str, np.ndarray]]:
    pattern, cool = {}, {}
    for name in FIELDS:
        delta, confidence = changes(tile, name)
        spatial = (len(tile.latitude_slots), len(tile.longitude_slots))
        pattern[name] = (.82 * delta).reshape(-1, *spatial)
        cool[name] = (.95 * delta * confidence).reshape(-1, *spatial)
    return dict(zip(MODES, (pattern, cool), strict=True))


def proxy(tile, field: str) -> dict[str, np.ndarray]:
    raw = monthly_tile(tile.root, tile.training, field, tile.latitude_slots, tile.longitude_slots,
                       tile.state.training_years)[..., 0]
    original = continuous_response(raw, climate_fit(tile.state, tile.training), (-1.5, 6.), .55)
    delta, confidence = changes(tile, field)
    return {"future-only": original, "historical-pattern": original + .82 * delta,
            "historical-cool": original + .95 * delta * confidence}
