"""Screen the balanced ensemble's growing season using only the required daily field."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
import xarray as xr

from balanced_members import fit_plan, training_features
from run_temperature import (
    DIMENSIONS, HERE, LAT, LON, Months, TRAIN_SCENARIOS, V8, baseline_paths, calendar_layout,
    equivalent_annual_indices, matched_jobs, projected_calendar, rnNSE, safe_workers, tile_files, write_indices, write_json,
)
from run_v4 import weather_batch
from future_model import estimate_tile_moments
from model_v3 import Calibration, DailyTileModel, daily_arrays, frequencies, temperature_adjustments
from prepare_v3 import DONOR_YEARS, YEARS
from history_temperature import changes
from temperature_check import MonthBlend


def evaluate_tile(tile):
    start = time.monotonic()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    interpolation = MonthBlend.create(months)
    strategy = tile.options[0]
    plan = tile.plans[strategy.name]
    geo = tile.latitude_slots, tile.longitude_slots
    fit = estimate_tile_moments(tile.root, tile.training, tile.state, *geo, ancillary_training=tile.ancillary_training)
    offset = temperature_adjustments(tile.root, tile.training, tile.state, plan, fit[0], fit[3], frequencies(plan),
                                     *geo, strategy.thermal)
    weather = DailyTileModel(fit, {"tas": daily_arrays(tile.root, plan, "tas", *geo)},
                             Calibration(offset, None, None), None)
    history_delta = (.82 * changes(tile, "tas")[0]).reshape(-1, len(tile.latitude), len(tile.longitude))
    coords = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    total = None
    for first in range(0, strategy.members, tile.batch):
        raw = weather_batch(tile, weather, layout, first, ("tas",), ancillary=False, monthly=months)["tas"]
        for initial in range(0, len(calendar), 730):
            dates = slice(initial, initial + 730)
            raw[:, dates] += interpolation.apply(history_delta, dates)
        daily = xr.Dataset({"tas": (DIMENSIONS, raw)}, coords=coords)
        # GSL has no historical-percentile input.
        indices = equivalent_annual_indices(daily, None, group_years=tile.index_years, columns=("GSL",))
        subtotal = indices.fillna(0).astype(np.float64).sum("realization")
        total = subtotal if total is None else total + subtotal
    value = (total / strategy.members).astype(np.float32)
    write_indices(value, tile.output / f"tile-{tile.first_row:03d}-balanced-season.nc")
    return tile.first_row, time.monotonic() - start


def score(truth, forecast, lat, lon):
    observation = np.zeros((86, len(LAT), len(LON)), dtype=np.float32)
    prediction = np.zeros_like(observation)
    observation[:, lat[:, None], lon] = truth.GSL.transpose("time", "lat", "lon").fillna(0).values
    prediction[:, lat[:, None], lon] = forecast.GSL.transpose("time", "lat", "lon").fillna(0).values
    return rnNSE.score(pd.DataFrame({"GSL": observation.ravel()}), pd.DataFrame({"GSL": prediction.ravel()}), "row_id")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=TRAIN_SCENARIOS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, config = matched_jobs(args.case, args.out.resolve())
    control = jobs[0].core
    features = training_features(control.training, control.state.training_years[DONOR_YEARS - YEARS[0]])
    plan, details = fit_plan(control, features)
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(evaluate_tile, replace(job.core, plans={control.options[0].name: plan})) for job in jobs]
        for number, item in enumerate(as_completed(pending), 1):
            print(f"{args.case} growing-season {number}/{len(jobs)} {item.result()}", flush=True)
    thermal, _, truth = baseline_paths(args.case)
    rows = config["tile_rows"]
    reference = tile_files(thermal, V8, rows)
    observed = tile_files(truth, "truth", rows)
    forecast = tile_files(args.out, "balanced-season", rows)
    geo = np.asarray(config["latitude_indices"]), np.asarray(config["longitude_indices"])
    values = {"v8": score(observed, reference, *geo), "balanced": score(observed, forecast, *geo)}
    write_json(args.out / "run.json", {"case": args.case, "permitted_donors": list(control.training),
                                      "GSL": values, "weather_selection": details})
    print(args.case, values, flush=True)


if __name__ == "__main__":
    main()
