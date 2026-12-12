"""Pool warming responses across climatologically similar native-grid neighbors."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from run_temperature import HERE, NATIVE_STAGE, LAT, LON, TRAIN_SCENARIOS, matched_jobs, rnNSE, write_json
from history_temperature import weighted_fit, history_state, CACHE, FIRST_YEAR, LAST_YEAR

FIELDS = ("tas", "tasmin", "tasmax")
RADIUS = 4
MODES = ("neighbor-shrinkage", "neighbor-empirical", "interpolated-pathway", "combined-response")


@dataclass(frozen=True)
class Halo:
    domain: np.ndarray
    sample_rows: np.ndarray
    sample_columns: np.ndarray
    land: np.ndarray
    climate: np.ndarray


def history_monthly(root, field, rows):
    array = np.load(root / f"{field}.npy", mmap_mode="r")
    return np.asarray(array[..., 0][:, :, rows, :])


def observations(root, names, field, rows, years):
    buffers = []
    for case in names:
        values = np.load(root / case / f"{field}_monthly.npy", mmap_mode="r")
        buffers.append(np.asarray(values[..., 0][:, :, rows, :])[years])
    return np.concatenate(buffers)


def neighbor_priors(h, slope, uncertainty):
    height, width = len(LAT), len(LON)
    central = np.searchsorted(h.domain, h.sample_rows)
    columns = h.sample_columns
    sample = slope[:, central[:, None], columns]
    temperature = h.climate[:, central[:, None], columns]
    land = h.land[central[:, None], columns]
    weight = np.zeros_like(sample)
    mean = np.zeros_like(sample)
    square = np.zeros_like(sample)
    expected_noise = np.zeros_like(sample)
    for dy in range(-RADIUS, RADIUS + 1):
        other = h.sample_rows + dy
        row = np.searchsorted(h.domain, other.clip(0, height - 1))
        active = (other >= 0) & (other < height)
        for dx in range(-RADIUS, RADIUS + 1):
            if dy == 0 and dx == 0:
                continue
            col = (columns + dx) % width
            reference = h.climate[:, row[:, None], col]
            neighbor = slope[:, row[:, None], col]
            local = np.exp(-.5 * ((reference - temperature) / 2.65) ** 2)
            surface = h.land[row[:, None], col]
            matching = np.where(surface == land, 1., .05)
            spatial = np.exp(-.5 * (dy ** 2 + dx ** 2) / 2.1 ** 2)
            w = local * matching * spatial * active[None, :, None]
            weight += w
            mean += w * neighbor
            square += w * neighbor ** 2
            expected_noise += w * uncertainty[:, row[:, None], col]
    weight = np.maximum(weight, .01)
    mean /= weight
    square /= weight
    expected_noise /= weight
    between = np.maximum(square - mean ** 2 - .70 * expected_noise, .012)
    own_noise = uncertainty[:, central[:, None], columns]
    shrink = .82 * own_noise / (between + own_noise + .01)
    return mean, shrink


def fit_response(tile, field):
    lat, lon = tile.latitude_slots, tile.longitude_slots
    rows = np.arange(max(0, int(lat[0]) - RADIUS), min(len(LAT), int(lat[-1]) + RADIUS + 1))
    eligible = tile.state.training_years
    climate = np.concatenate([tile.state.training[case][eligible] for case in tile.training]).astype(np.float32)
    previous = history_state(tile.root)
    seasons = observations(tile.root, tile.training, field, rows, eligible)
    archive = history_monthly(CACHE, field, rows)
    global_weather = np.r_[climate, previous]
    weights = np.r_[np.ones(len(climate), np.float32),
                    .95 * np.exp2(np.arange(FIRST_YEAR - LAST_YEAR, 1, dtype=np.float32) / 30.)]
    raw = np.concatenate((seasons, archive))
    fit = weighted_fit(global_weather, raw, weights)
    fitted = fit(global_weather)
    residual = raw - fitted
    # The data are consecutive simulation years. Reduce the effective degrees of freedom
    # to account for multi-year weather persistence.
    denominator = np.sum(weights * (global_weather - fit.pivot) ** 2)
    variance = np.einsum("t,tmij,tmij->mij", weights, residual, residual, optimize=False)
    variance *= np.float32(2.6 / (weights.sum() * denominator))
    mask, _ = rnNSE._decode_mask()
    climatology = archive.mean(axis=0)
    halo = Halo(rows, lat, lon, mask[rows] >= 0, climatology)
    pooled, strength = neighbor_priors(halo, fit.slope, variance)
    row = np.searchsorted(rows, lat)
    change = pooled - fit.slope[:, row[:, None], lon]
    corrected = {}
    for mode in MODES[:2]:
        amount = .52 if mode == MODES[0] else strength
        offset = (tile.state.projected - fit.pivot)[:, None, None, None] * (change * amount)[None, :]
        corrected[mode] = offset.clip(-.75, .75).astype(np.float32)
    if not eligible.all():
        raise ValueError("Calendar matching expects continuous training pathways")
    trajectories = np.stack([tile.state.training[case] for case in tile.training])
    low, high = trajectories.min(axis=0), trajectories.max(axis=0)
    forced = tile.state.projected
    outside = np.maximum(np.maximum(low - forced, forced - high), 0.)
    distance = np.abs(trajectories - forced)
    reliability = (.18 + .47 * np.exp(-.5 * (outside / .48) ** 2))
    preferences = np.exp(-.5 * (distance / .55) ** 2) + 1.e-12
    blend = preferences / preferences.sum(axis=0)
    offsets = residual[:len(climate), :, row[:, None], lon]
    offsets = offsets.reshape(len(tile.training), len(forced), 12, len(row), len(lon))
    smooth = gaussian_filter1d(offsets, 5.5, axis=1, mode="nearest")
    common = np.einsum("cy,cymij->ymij", blend, smooth, optimize=False)
    corrected["interpolated-pathway"] = (reliability[:, None, None, None] * common).clip(-.40, .40).astype(np.float32)
    corrected["combined-response"] = corrected["interpolated-pathway"] + corrected["neighbor-empirical"]
    return corrected, fit(tile.state.projected)[:, :, row[:, None], lon]


def screen():
    data = {}
    mask, latitude = rnNSE._decode_mask()
    for case in TRAIN_SCENARIOS:
        jobs, _ = matched_jobs(case, HERE, rows=None)
        result = {field: {mode: np.zeros(2, dtype=np.float64) for mode in ("local", *MODES)} for field in FIELDS}
        normalization = 0.
        for job in jobs:
            tile = job.core
            area = np.cos(np.deg2rad(latitude[tile.latitude_slots]))[:, None]
            area = area * (mask[tile.latitude_slots[:, None], tile.longitude_slots] >= 0)
            normalization += area.sum()
            for field in FIELDS:
                alternatives, baseline = fit_response(tile, field)
                truth = np.load(NATIVE_STAGE / case / f"{field}_monthly.npy", mmap_mode="r")
                truth = truth[..., 0][:, :, tile.latitude_slots[:, None], tile.longitude_slots]
                reference = baseline - truth
                modes = {"local": reference, **{mode: reference + value for mode, value in alternatives.items()}}
                for mode, residual in modes.items():
                    result[field][mode] += [np.sum(area * np.square(np.mean(residual, axis=0)).mean(axis=0)),
                                            np.sum(area * np.mean(residual ** 2, axis=(0, 1)))]
        data[case] = {field: {mode: {
                                 "climatology_rmse_k": float(np.sqrt(value[0] / normalization)),
                                 "monthly_rmse_k": float(np.sqrt(value[1] / normalization)),
                             } for mode, value in results.items()} for field, results in result.items()}
        print(case, data[case], flush=True)
    write_json(HERE / "spatial-response-screen.json", data)


if __name__ == "__main__":
    screen()
