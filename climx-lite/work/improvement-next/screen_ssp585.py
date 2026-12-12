"""Measure the effect of SSP5-8.5 on Lite monthly weather with fixed global forcing."""
import json
from pathlib import Path

import numpy as np

from thermal_balance import LITE, LITE_STAGE, climate_fit, continuous_response, learn_gmst, monthly_tile, write_json
from run_v5 import LAT, LON, rnNSE


def main() -> None:
    layout = json.loads((LITE_STAGE / "ssp126/manifest.json").read_text())
    latitude, longitude = map(np.asarray, (layout["latitude"], layout["longitude"]))
    nlat, nlon = len(latitude), len(longitude)
    y, x = np.arange(nlat), np.arange(nlon)
    nearest_lat = np.abs(np.asarray(LAT)[:, None] - latitude).argmin(axis=1)
    nearest_lon = np.abs(np.asarray(LON)[:, None] - longitude).argmin(axis=1)
    region, _ = rnNSE._decode_mask()
    native_area = np.cos(np.deg2rad(np.asarray(LAT)))[:, None] * (region >= 0)
    grouped = (nearest_lat[:, None] * nlon + nearest_lon).ravel()
    weight = np.bincount(grouped, weights=native_area.ravel(), minlength=nlat*nlon).reshape(nlat, nlon)
    weight /= weight.sum()
    results = {}
    for target, baseline in (("ssp126", "ssp370"), ("ssp370", "ssp126")):
        full = baseline, "ssp585"
        climate = learn_gmst(full, target, native=LITE_STAGE, lite=LITE)
        measures = {}
        for field in ("tas", "tasmin", "tasmax", "pr"):
            actual = monthly_tile(LITE_STAGE, (target,), field, y, x, climate.training_years)[..., 0]
            limits = (-.45, .45) if field == "pr" else (-1.5, 6.)
            errors = []
            for train in ((baseline,), full):
                source = monthly_tile(LITE_STAGE, train, field, y, x, climate.training_years)[..., 0]
                prediction = continuous_response(source, climate_fit(climate, train), limits, .52)
                errors.append(float(np.sqrt((np.square(actual-prediction) * weight).mean(axis=(0, 1)).sum())))
            before, after = errors
            measures[field] = {"one_weather_scenario": before, "added_ssp585_weather": after, "change": after-before}
        results[target] = measures
    print(results, flush=True)
    write_json(Path(__file__).with_name("ssp585-monthly-screen.json"), {
        "scope": "Lite monthly weather RMSE only, fixed global forcing state; no daily or leaderboard evaluation",
        "results": results,
    })


if __name__ == "__main__":
    main()
