"""Screen continuous calendar responses for wet days and five-day storm amounts."""
from __future__ import annotations

import numpy as np

from recent_rain import HERE, project
from run_v11 import TRAIN_SCENARIOS, checked_inputs, write_json
from calibrate_daily import climate_fit
from climx_analog import rnNSE
from native_inputs import DAYS_IN_MONTH, SAMPLE_LAT, SAMPLE_LON
from rain_spells import seasons

YEARS = 85
MONTH_START = np.r_[0, DAYS_IN_MONTH.cumsum()]
SEASON = seasons(np.arange(12))
BLOCKS = [slice(start, min(start + 10, YEARS)) for start in range(1, YEARS, 10)]


def summaries(tile, case, lat, lon):
    path = tile.root / case / "pr_truth.npy"
    daily = np.load(path, mmap_mode="r")
    weather = np.empty((YEARS, 12, len(lat), 2), dtype=np.float32)
    for year in range(YEARS):
        start = year * 365
        to = start + 365
        raw = daily[max(start - 4, 0):to][:, lat, lon] * np.float32(86400.)
        wet = raw[-365:] >= 1.
        if year == 0:
            raw = np.pad(raw, ((4, 0), (0, 0)), mode="edge")
        running = np.cumsum(np.concatenate([np.zeros_like(raw[:1]), raw]), axis=0, dtype=np.float64)
        five_days = (running[5:] - running[:-5]).astype(np.float32)
        for month, (a, b) in enumerate(zip(MONTH_START[:-1], MONTH_START[1:], strict=True)):
            weather[year, month, :, 0] = wet[a:b].mean(axis=0)
            peak = np.partition(five_days[a:b], -3, axis=0)[-3:].mean(axis=0)
            weather[year, month, :, 1] = np.log1p(peak / 4.)
    if not np.isfinite(weather).all():
        raise ValueError(f"Invalid rain summaries for {case}")
    return weather


def rms(actual, candidate, weights):
    error = np.stack([(candidate[use] - actual[use]).mean(axis=0) for use in BLOCKS])
    per_site = np.square(error).mean(axis=(0, 1))
    values = np.sqrt(np.sum(per_site * weights[:, None], axis=0))
    return dict(zip(("wet_days", "five_day_heavy_amount"), values.tolist(), strict=True))


def main():
    mask, latitude = rnNSE._decode_mask()
    sampled = mask[SAMPLE_LAT[:, None], SAMPLE_LON]
    lat, lon = np.nonzero(sampled >= 0)
    region = sampled[lat, lon]
    area = np.cos(np.deg2rad(latitude[SAMPLE_LAT[lat]]))
    weights = area / np.bincount(region, weights=area)[region]
    north_and_central_australia = np.flatnonzero(np.isin(region, [39, 40]))
    groups = {"all": (slice(None), weights / weights.sum()),
              "australia_north_central": (north_and_central_australia,
                                          weights[north_and_central_australia] / weights[north_and_central_australia].sum())}
    jobs = {case: checked_inputs(case, HERE, [0])[0][0].core for case in TRAIN_SCENARIOS}
    data = {case: summaries(tile, case, lat, lon) for case, tile in jobs.items()}
    outputs = {}
    for case, tile in jobs.items():
        training = tile.training
        assert case not in training and tile.state.holdout_observed is None
        active = tile.state.training_years[:YEARS]
        training_columns = np.tile(np.flatnonzero(tile.state.training_years) < YEARS, len(training))
        local = np.concatenate([data[name][active] for name in training])
        learned = climate_fit(tile.state, training)
        weights_by_year = learned.kernel[:YEARS, training_columns]
        weights_by_year /= weights_by_year.sum(axis=1, keepdims=True)
        normal = local.mean(axis=0)
        anomalies = project(.78 * weights_by_year + .22 / len(local), local) - normal
        grouped = np.stack([np.average(anomalies[:, SEASON == season], axis=1, weights=DAYS_IN_MONTH[SEASON == season])
                            for season in range(4)], axis=1)
        coarse = grouped[:, SEASON]
        smooth = .60 * anomalies + .20 * (np.roll(anomalies, 1, axis=1) + np.roll(anomalies, -1, axis=1))
        results = {}
        for name, (use, weights) in groups.items():
            reference = (normal + coarse)[:, :, use]
            seasonal = (normal + .50 * (coarse + smooth))[:, :, use]
            results[name] = {"four_seasons": rms(data[case][:, :, use], reference, weights),
                             "smooth_months": rms(data[case][:, :, use], seasonal, weights)}
        outputs[case] = results
        print(case, results, flush=True)
    write_json(HERE / "rain-calendar.json", {"scope": "Ten-year RMSE of month-specific weather summaries",
                                             "holdouts": outputs})


if __name__ == "__main__":
    main()
