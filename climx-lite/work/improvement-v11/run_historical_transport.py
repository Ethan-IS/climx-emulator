"""Verify recent historical daily-temperature quantile transfer against V10."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from historical_transport import CACHE, FIELDS, HERE, MODE, apply, learn
from run_seasonal import V10, evaluate
from run_temperature import (
    DIMENSIONS, Months, THERMAL_COLUMNS, TRAIN_SCENARIOS, V8, calendar_layout, equivalent_annual_indices,
    historical_weather, history_for, indices_xclim, matched_jobs, projected_calendar, read, safe_workers,
    write_indices, write_json,
)
from temperature_check import MonthBlend

INDICES = tuple(name for name in THERMAL_COLUMNS if name != "GSL")


def trial(job, control):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    path = tile.output / f"{stem}-{MODE}.nc"
    receipt = tile.output / f"{stem}-check.json"
    if path.is_file() and receipt.is_file():
        return read(receipt)
    began = time.monotonic()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    parameters = learn(tile)
    indices_xclim._PERCENTILE_CACHE.clear()
    historical = history_for(tile)
    generate = historical_weather(job, layout, months)
    fit = time.monotonic() - began
    coordinates = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    members = tile.options[0].members
    totals = None
    for first in range(0, members, tile.batch):
        _, baseline = next(generate(first, (V8,)))
        weather = apply(baseline, parameters, blend)
        if not all(np.isfinite(value).all() for value in weather.values()):
            raise ValueError("Invalid corrected temperature")
        daily = xr.Dataset({name: (DIMENSIONS, value) for name, value in weather.items()}, coords=coordinates)
        annual = equivalent_annual_indices(daily, historical, group_years=tile.index_years, columns=INDICES)
        summed = annual.fillna(0).astype(np.float64).sum("realization")
        totals = summed if totals is None else totals + summed
    with xr.open_dataset(control / f"{stem}-{V10}.nc") as current:
        forecast = (totals / members).astype(np.float32)[list(INDICES)]
        complete = xr.concat([current[list(INDICES)].isel(time=[0]), forecast.isel(time=slice(1, None))], dim="time")
        complete["GSL"] = current["GSL"]
        write_indices(complete[list(THERMAL_COLUMNS)].transpose("time", "lat", "lon"), path)
    record = {"row": tile.first_row, "training": list(tile.training), "fit_seconds": fit,
              "elapsed_seconds": time.monotonic() - began,
              "mean_absolute_shift_kelvin": {field: float(np.abs(spec.shift).mean()) for field, spec in parameters.items()}}
    write_json(receipt, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=TRAIN_SCENARIOS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out.resolve()
    control = HERE.parent / "improvement-v10" / f"region-confirm-{args.case}"
    v10 = read(control / "run.json")["configuration"]
    jobs, config = matched_jobs(args.case, output)
    invariants = ("target", "train", "members", "batch", "latitude_indices", "longitude_indices",
                  "index_years", "fitted_gmst_from", "donor_sources")
    if any(config[key] != v10[key] for key in invariants):
        raise ValueError("The paired coordinates or ensemble changed")
    config.update(
        mode=MODE, used_latitude_indices=config["latitude_indices"],
        control_sha256=hashlib.sha256((control / "run.json").read_bytes()).hexdigest(),
        sources={name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                 for name in ("historical_transport.py", "run_historical_transport.py", "history_quantile_screen.py")},
        training_cache={f"{case}-{field}": hashlib.sha256((CACHE / f"{case}-{field}.npy").read_bytes()).hexdigest()
                        for case in ("history", *config["train"]) for field in FIELDS},
    )
    manifest = output / "configuration.json"
    if manifest.is_file() and read(manifest) != config:
        raise ValueError("Another run uses this output folder")
    write_json(manifest, config)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        results = [pool.submit(trial, job, control) for job in jobs]
        for number, done in enumerate(as_completed(results), 1):
            print(f"{args.case} historical quantiles {number}/{len(jobs)} {done.result()}", flush=True)
    scores = evaluate(control, output, config, (MODE,))
    write_json(output / "run.json", {"configuration": config, "scores": scores,
                                     "elapsed_seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
