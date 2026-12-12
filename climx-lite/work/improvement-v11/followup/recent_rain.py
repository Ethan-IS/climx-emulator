"""Screen a recent historical rain prior on the V11 holdout grid."""
from __future__ import annotations

from pathlib import Path
import time
import sys

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bias-model"))
from run_v11 import TRAIN_SCENARIOS, checked_inputs, write_json
from calibrate_daily import climate_fit
from calibrate_spells import continuation, log_ratio, projection, rolling_tail, wet_excess, wet_rate
from climx_analog import official_file, rnNSE
from climx_native import array_metadata, as_daily_hdf5, day_bounds
from native_inputs import SAMPLE_LAT, SAMPLE_LON
from prepare_v7 import CACHE, pool_matrix
from rain_spells import ROLL_PEAK, RUN_BINS, seasons, summarize

HISTORY_YEARS = np.arange(1985, 2015)
DECADES = [slice(i, min(i + 10, 86)) for i in range(1, 86, 10)]
METRICS = ("wet_rate", "dry_continuation", "wet_continuation", "wet_amount", "five_day_tail", "five_day_peak")


def history(tile, rows, cols):
    source = official_file(tile.root.parent, "hist_train_1932_2014")
    _, _, calendar = array_metadata(source)
    start, end = day_bounds(calendar, int(HISTORY_YEARS[0]), int(HISTORY_YEARS[-1]))
    index = calendar.dt.year.values[start:end]
    years, day_counts = np.unique(index, return_counts=True)
    np.testing.assert_array_equal(years, HISTORY_YEARS)
    assert np.all(day_counts[:-1] == 365) and day_counts[-1] in (364, 365)
    seasonal = seasons(calendar.dt.month.values[start:end] - 1)
    matrix = pool_matrix()
    local, regional = [], []
    with h5py.File(source, rdcc_nbytes=24 * 1024**2) as raw:
        daily = as_daily_hdf5(raw, "pr")
        for year, count in enumerate(day_counts):
            offset = year * 365
            first, last = start + offset, start + offset + count
            following = min(daily.shape[1] - last, 2)
            window = daily[:, first - 8:last + following]
            slots = np.pad(seasonal[offset:offset + count], (8, following), constant_values=-1)
            summary = summarize(window, slots, 4)
            local.append(summary[:, rows, cols])
            full = summary.reshape(4, matrix.shape[1], -1)
            regional.append(np.stack([matrix @ month for month in full]))
    with np.load(tile.root / "native-historical-gmst.npz") as values:
        indices = np.searchsorted(values["years"], HISTORY_YEARS)
        np.testing.assert_array_equal(values["years"][indices], HISTORY_YEARS)
        climate = gaussian_filter1d(values["temperature"], 3, mode="nearest")[indices]
    return np.stack(local), np.stack(regional), climate


def target_fields(local, regional, center, region_center, zones):
    def probability(metric):
        near, mean = metric(local), metric(center)
        response = metric(regional) - metric(region_center)
        return (near + .24 * (response[:, :, zones] - (near - mean))).clip(.001, .999)

    def amount(metric, floor):
        near, mean = metric(local), metric(center)
        response = log_ratio(metric(regional), metric(region_center), floor)
        shift = (.24 * (response[:, :, zones] - log_ratio(near, mean, floor))).clip(-.20, .20)
        return np.maximum((near + floor) * np.exp(shift) - floor, 0.)

    return (probability(continuation), probability(wet_rate), amount(wet_excess, 1.), amount(rolling_tail, 4.),
            amount(lambda data: data[..., ROLL_PEAK], 4.))


def descriptors(*args):
    spells, frequency, mean, tail, peak = target_fields(*args)
    return np.stack([frequency, spells[..., RUN_BINS - 1], spells[..., 2 * RUN_BINS - 1],
                     np.log1p(mean), np.log1p(tail / 4.), np.log1p(peak / 4.)], axis=-1)


def project(weights, data):
    # Finite matrix products can leave spurious IEEE flags in the Accelerate BLAS.
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        result = projection(weights, data)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite projected rain statistics")
    return result


def history_weights(past, future):
    distance = np.abs(future[:, None] - past)
    near = distance.min(axis=1, keepdims=True)
    similarity = np.exp(-.5 * (distance - near) ** 2 / .38**2)
    similarity /= similarity.sum(axis=1, keepdims=True)
    share = .40 * np.exp(-.5 * np.square(near / .68))
    return similarity.astype(np.float32), share[:, 0].astype(np.float32)


def historical_prior(model, previous, weights, share):
    scale = share.reshape(len(share), *((1,) * (model.ndim - 1)))
    return model + scale * (project(weights, previous) - model)


def measured(stats):
    pooled = np.stack([stats[block].sum(axis=0) for block in DECADES])
    spells = continuation(pooled)
    return np.stack([wet_rate(pooled), spells[..., RUN_BINS - 1], spells[..., 2 * RUN_BINS - 1],
                     np.log1p(wet_excess(pooled)), np.log1p(rolling_tail(pooled) / 4.),
                     np.log1p(decade_average(stats)[..., ROLL_PEAK] / 4.)], axis=-1)


def decade_average(stats):
    return np.stack([stats[block].mean(axis=0) for block in DECADES])


def compare(expected, predicted, weights):
    squared = (decade_average(predicted) - expected) ** 2
    score = np.sqrt(np.sum(squared.mean(axis=(0, 1)) * weights[:, None], axis=0))
    return dict(zip(METRICS, score.tolist(), strict=True))


def main():
    began = time.monotonic()
    mask, latitude = rnNSE._decode_mask()
    selected = mask[SAMPLE_LAT[:, None], SAMPLE_LON]
    pixel_lat, pixel_lon = np.nonzero(selected >= 0)
    rows, cols = SAMPLE_LAT[pixel_lat], SAMPLE_LON[pixel_lon]
    zones = mask[rows, cols]
    area = np.cos(np.deg2rad(latitude[rows]))
    weights = area / np.bincount(zones, weights=area)[zones] / len(np.unique(zones))
    assert len(zones) == 1746 and np.isclose(weights.sum(), 1.)
    tile_state = {case: checked_inputs(case, HERE, [0])[0][0].core for case in TRAIN_SCENARIOS}
    local_history, region_history, history_climate = history(next(iter(tile_state.values())), rows, cols)
    print(f"Historical weather ready in {time.monotonic() - began:.1f}s", flush=True)
    local, regional = {}, {}
    for case in TRAIN_SCENARIOS:
        local[case] = np.load(CACHE / case / "local.npy", mmap_mode="r")[:, :, rows, cols, :]
        regional[case] = np.load(CACHE / case / "regional.npy", mmap_mode="r")
    results = {}
    for case, tile in tile_state.items():
        training = tile.training
        assert case not in training and tile.state.holdout_observed is None
        eligible = tile.state.training_years
        site = np.concatenate([local[name][eligible] for name in training])
        area = np.concatenate([regional[name][eligible] for name in training])
        fit = climate_fit(tile.state, training)
        kernel = .78 * fit.kernel + .22 / len(site)
        site_projection, area_projection = project(kernel, site), project(kernel, area)
        site_mean, area_mean = site.mean(axis=0), area.mean(axis=0)
        baseline = descriptors(site_projection, area_projection, site_mean, area_mean, zones)
        similarity, history_share = history_weights(history_climate, tile.state.projected)
        historical = descriptors(
            historical_prior(site_projection, local_history, similarity, history_share),
            historical_prior(area_projection, region_history, similarity, history_share),
            site_mean, area_mean, zones,
        )
        seen = measured(local[case])
        result = {"future_only": compare(seen, baseline, weights), "recent_history": compare(seen, historical, weights),
                  "training": list(training), "early_history_weight": float(history_share[:15].mean())}
        results[case] = result
        print(case, result, flush=True)
    write_json(HERE / "recent-rain.json", {"scope": "Native-grid daily weather statistics, 10-year RMSE, not annual nNSE",
                                           "history": HISTORY_YEARS.tolist(), "results": results,
                                           "seconds": time.monotonic() - began})


if __name__ == "__main__":
    main()
