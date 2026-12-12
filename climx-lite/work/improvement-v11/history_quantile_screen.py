"""Check whether recent native historical daily weather improves seasonal quantile targets."""
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d

from seasonal_response import CYCLE, HERE, MONTHS, YEARS
from run_temperature import NATIVE_STAGE, TRAIN_SCENARIOS, matched_jobs, rnNSE, write_json
from climx_analog import official_file
from climx_native import array_metadata, as_daily_hdf5, day_bounds
from native_inputs import SAMPLE_LAT, SAMPLE_LON

FIELDS = ("tasmin", "tasmax")
LEVELS = (.10, .50, .90)
SEASONS = ((MONTHS + 1) % 12) // 3
PAST = np.arange(1965, 2015)
FUTURE = YEARS[:-1]


def quantiles(values):
    return np.stack([np.quantile(values[:, SEASONS[:values.shape[1]] == season], LEVELS, axis=1).transpose(1, 2, 3, 0)
                     for season in range(4)], axis=1).astype(np.float32)


def recent_weather(field, summarize=quantiles):
    filename = official_file(NATIVE_STAGE.parent, "hist_train_1932_2014")
    _, _, days = array_metadata(filename)
    start, stop = day_bounds(days, int(PAST[0]), int(PAST[-1]))
    years, day_counts = np.unique(days.dt.year.values[start:stop], return_counts=True)
    np.testing.assert_array_equal(years, PAST)
    if not (np.all(day_counts[:-1] == CYCLE) and day_counts[-1] in (CYCLE, CYCLE - 1)):
        raise ValueError("Unexpected historical daily calendar")
    complete_end = stop if day_counts[-1] == CYCLE else stop - day_counts[-1]
    chunks = []
    with h5py.File(filename, rdcc_nbytes=64 * 1024**2) as file:
        raw = as_daily_hdf5(file, field)
        for left in range(start, complete_end, 2 * CYCLE):
            subset = raw[0, left:min(left + 2 * CYCLE, complete_end)][:, SAMPLE_LAT[:, None], SAMPLE_LON]
            chunks.append(summarize(subset.reshape(-1, CYCLE, len(SAMPLE_LAT), len(SAMPLE_LON))))
        if complete_end < stop:
            last = raw[0, complete_end:stop][:, SAMPLE_LAT[:, None], SAMPLE_LON]
            chunks.append(summarize(last[None]))
    return np.concatenate(chunks)


def future_weather(case, field, summarize=quantiles):
    raw = np.load(NATIVE_STAGE / case / f"{field}_truth.npy", mmap_mode="r")
    data = raw[:len(FUTURE) * CYCLE].reshape(len(FUTURE), CYCLE, len(SAMPLE_LAT), len(SAMPLE_LON))
    return np.concatenate([summarize(data[start:start + 5]) for start in range(0, len(FUTURE), 5)])


def solve(signal, samples, importance, test):
    weights = (importance / importance.sum()).astype(np.float32)
    origin = float(np.sum(weights * signal))
    difference = (signal - origin).astype(np.float32)
    location = np.einsum("t,t...->...", weights, samples, optimize=False)
    response = np.einsum("t,t...->...", weights * difference, samples - location,
                         optimize=False) / (np.sum(weights * difference ** 2) + .24 ** 2)
    return location + (test - origin)[:, None, None, None, None] * response


def region_weights():
    mask, native = rnNSE._decode_mask()
    selected = mask[SAMPLE_LAT[:, None], SAMPLE_LON]
    weight = np.cos(np.deg2rad(native[SAMPLE_LAT]))[:, None] * np.ones((1, len(SAMPLE_LON)))
    weight[selected < 0] = 0.
    for region in np.unique(selected[selected >= 0]):
        active = selected == region
        weight[active] /= weight[active].sum()
    return weight / weight.sum()


def score(truth, predicted, weights):
    errors = truth - predicted
    annual = np.square(errors.mean(axis=0)).mean(axis=0)
    decadal = np.mean([np.square(errors[start:start + 10].mean(axis=0)).mean(axis=0)
                       for start in range(0, len(FUTURE), 10)], axis=0)
    return {name: np.sqrt(np.sum(weights[..., None] * values, axis=(0, 1))).tolist()
            for name, values in (("climatology_rmse_kelvin", annual), ("decadal_rmse_kelvin", decadal))}


def main():
    weights = region_weights()
    with np.load(NATIVE_STAGE / "native-historical-gmst.npz") as values:
        places = np.searchsorted(values["years"], PAST)
        np.testing.assert_array_equal(values["years"][places], PAST)
        old_climate = gaussian_filter1d(values["temperature"], 3, mode="nearest")[places]
    all_results = {case: {} for case in TRAIN_SCENARIOS}
    splits = {case: matched_jobs(case, HERE, rows=[0])[0][0].core for case in TRAIN_SCENARIOS}
    for field in FIELDS:
        before = recent_weather(field)
        daily_targets = {case: future_weather(case, field) for case in TRAIN_SCENARIOS}
        for case, row in all_results.items():
            tile = splits[case]
            state = tile.state
            y = np.concatenate([daily_targets[other] for other in tile.training])
            w = np.concatenate([state.training[other][:-1] for other in tile.training])
            x = state.projected[:-1].astype(np.float32)
            base = solve(w, y, np.ones(len(w)), x)
            enhanced = solve(np.r_[w, old_climate].astype(np.float32), np.concatenate([y, before]),
                             np.r_[np.ones(len(w)), .95 * np.exp2((PAST - 2014) / 30.)], x)
            row[field] = {name: score(daily_targets[case], data, weights)
                          for name, data in (("future_only", base), ("with_historical_daily", enhanced))}
            print(case, field, row[field], flush=True)
    write_json(HERE / "history-quantile-screen.json", {
        "scope": "Paired native daily quantile target diagnostic, not official nNSE.",
        "quantiles": list(LEVELS), "historical_years": [int(PAST[0]), int(PAST[-1])], "holdouts": all_results,
    })


if __name__ == "__main__":
    main()
