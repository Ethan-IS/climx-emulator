"""Transfer the learned recent-historical change in seasonal daily temperature quantiles."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from seasonal_response import HERE, MONTHS
from run_temperature import TRAIN_SCENARIOS
from native_inputs import SAMPLE_LAT, SAMPLE_LON
from history_temperature import daily_shifts
from temperature_check import MonthBlend
from history_quantile_screen import FIELDS, FUTURE, LEVELS, PAST, recent_weather, future_weather, solve

CACHE = HERE / "native-monthly-quantiles"
MODE = "historical-quantiles"


def monthly_quantiles(values):
    months = MONTHS[:values.shape[1]]
    return np.stack([np.quantile(values[:, months == month], LEVELS, axis=1).transpose(1, 2, 3, 0)
                     for month in range(12)], axis=1).astype(np.float32)


def prepare():
    CACHE.mkdir(exist_ok=True)
    for field in FIELDS:
        targets = {"history": lambda: recent_weather(field, monthly_quantiles),
                   **{case: lambda case=case: future_weather(case, field, monthly_quantiles) for case in TRAIN_SCENARIOS}}
        for name, build in targets.items():
            path = CACHE / f"{name}-{field}.npy"
            if not path.is_file():
                data = build()
                if not np.isfinite(data).all():
                    raise ValueError(f"Invalid daily quantile in {name}-{field}")
                temporary = path.with_suffix(".part.npy")
                np.save(temporary, data, allow_pickle=False)
                temporary.replace(path)
                print(f"{name} {field} {data.shape}", flush=True)


@dataclass(frozen=True)
class Transfer:
    baseline: np.ndarray
    shift: np.ndarray


def learn(tile):
    rows = np.searchsorted(SAMPLE_LAT, tile.latitude_slots)
    cols = np.searchsorted(SAMPLE_LON, tile.longitude_slots)
    np.testing.assert_array_equal(SAMPLE_LAT[rows], tile.latitude_slots)
    np.testing.assert_array_equal(SAMPLE_LON[cols], tile.longitude_slots)
    with np.load(tile.root / "native-historical-gmst.npz") as archive:
        positions = np.searchsorted(archive["years"], PAST)
        np.testing.assert_array_equal(archive["years"][positions], PAST)
        history = gaussian_filter1d(archive["temperature"], 3, mode="nearest")[positions]
    state = tile.state
    trained = np.concatenate([state.training[case][:len(FUTURE)] for case in tile.training]).astype(np.float32)
    strength = np.r_[np.ones(len(trained)), .95 * np.exp2((PAST - 2014) / 30.)].astype(np.float32)
    projected = state.projected.astype(np.float32)
    shifts = daily_shifts(tile)["historical-pattern"]
    result = {}
    for field in FIELDS:
        observations = np.concatenate([
            np.load(CACHE / f"{case}-{field}.npy", mmap_mode="r")[:, :, rows[:, None], cols, :]
            for case in tile.training
        ])
        before = np.load(CACHE / f"history-{field}.npy", mmap_mode="r")[:, :, rows[:, None], cols, :]
        future_only = solve(trained, observations, strength[:len(trained)], projected)
        prior = solve(np.r_[trained, history].astype(np.float32), np.concatenate([observations, before]),
                      strength, projected)
        existing = shifts[field].reshape(*future_only.shape[:-1])
        difference = prior - future_only
        shape = difference - difference[..., 1, None]
        midpoint = difference[..., 1] - existing
        shift = (.80 * shape + .60 * midpoint[..., None]).clip(-.55, .55)
        grid = future_only + existing[..., None]
        # Preserve the order of temperatures within the estimated daily distribution.
        for i in (0, 2):
            extent = .40 * np.abs(grid[..., i] - grid[..., 1]).clip(.15)
            shift[..., i] = shift[..., 1] + (shift[..., i] - shift[..., 1]).clip(-extent, extent)
        # Preserve the verified initialization in the first projected year.
        shift[0] = 0.
        result[field] = Transfer(grid.reshape(-1, *grid.shape[2:]), shift.reshape(-1, *shift.shape[2:]))
    return result


def apply(fields, parameters, blend: MonthBlend):
    response = {"tas": fields["tas"]}
    days = fields["tas"].shape[1]
    for field in FIELDS:
        original = fields[field]
        total = np.empty_like(original)
        guide = parameters[field]
        for start in range(0, days, 730):
            part = slice(start, start + 730)
            q = np.stack([blend.apply(guide.baseline[..., i], part) for i in range(3)], axis=-1)
            correction = np.stack([blend.apply(guide.shift[..., i], part) for i in range(3)], axis=-1)
            x = original[:, part]
            lower = ((x - q[..., 0]) / (q[..., 1] - q[..., 0]).clip(.08)).clip(0., 1.)
            upper = ((x - q[..., 1]) / (q[..., 2] - q[..., 1]).clip(.08)).clip(0., 1.)
            shift = np.where(x <= q[..., 1], correction[..., 0] + lower * (correction[..., 1] - correction[..., 0]),
                             correction[..., 1] + upper * (correction[..., 2] - correction[..., 1]))
            total[:, part] = x + shift
        total[:, :365] = original[:, :365]
        response[field] = total
    np.minimum(response["tasmin"], response["tas"], out=response["tasmin"])
    np.maximum(response["tasmax"], response["tas"], out=response["tasmax"])
    return response


if __name__ == "__main__":
    prepare()
