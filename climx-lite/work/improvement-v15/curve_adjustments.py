"""Generate a training-only nonlinear daily-temperature displacement."""
from __future__ import annotations

import numpy as np

from rain_donors import HERE
from screen_thermal_curve import blocks, fit, temperature
from history_temperature import history_state
from native_inputs import SAMPLE_LAT, SAMPLE_LON, THERMAL
from prepare_v7 import region_grid


def curve_fit(tile):
    if tile.target in tile.training or tile.state.holdout_observed is not None:
        raise ValueError("Cannot fit a climate response to the target scenario's weather")
    groups, areas = region_grid()
    region = groups[SAMPLE_LAT[:, None], SAMPLE_LON].ravel()
    area = areas[SAMPLE_LAT[:, None], SAMPLE_LON].ravel()
    active = tile.state.training_years.copy()
    active[-1] = False
    names = ("history", *tile.training)
    temperatures = (history_state(tile.root), *(tile.state.training[name][active] for name in tile.training))
    warming = tuple(map(blocks, temperatures))
    years = np.arange(len(warming[0]))
    previous = .87 * np.exp2((years - len(years) + 1) * 5. / 30.)
    weight = np.r_[previous, np.ones(sum(len(x) for x in warming[1:]))]
    weight /= weight.sum()
    available = (slice(None), *(active for _ in tile.training))
    deltas = {}
    for field in THERMAL:
        records = [blocks(temperature(tile.root, name, field)[use]).reshape(len(w), 12, -1)
                   for name, use, w in zip(names, available, warming, strict=True)]
        modeled = fit(np.concatenate(warming), np.concatenate(records), weight, tile.state.projected, region, area)
        delta = (modeled["pooled-curve"] - modeled["linear"]).astype(np.float32)
        delta[0] = 0.
        deltas[field] = delta.reshape(86 * 12, len(SAMPLE_LAT), len(SAMPLE_LON))
    return deltas


def cache(tile, folder):
    fits = curve_fit(tile)
    folder.mkdir(parents=True, exist_ok=True)
    name = folder / f"{tile.target}-monthly-curvature.npz"
    with name.with_suffix(".pending.npz").open("wb") as handle:
        np.savez(handle, **fits)
    name.with_suffix(".pending.npz").replace(name)
    return name


def from_cache(tile, source):
    rows = np.searchsorted(SAMPLE_LAT, tile.latitude_slots)
    columns = np.searchsorted(SAMPLE_LON, tile.longitude_slots)
    np.testing.assert_array_equal(SAMPLE_LAT[rows], tile.latitude_slots)
    np.testing.assert_array_equal(SAMPLE_LON[columns], tile.longitude_slots)
    with np.load(source, allow_pickle=False) as fit:
        return {field: fit[field][:, rows[:, None], columns] for field in THERMAL}
