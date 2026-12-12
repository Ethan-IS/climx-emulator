"""Evaluate the conditional-distribution weather generator on matched ClimX holdouts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from weather_quantiles import CACHE, FIELDS, HERE, HISTORY, WORK
from quantile_weather import LABEL, prepare, weather_batch
from run_v11 import (
    CLIMX_INDEX_COLUMNS, DIMENSIONS, Months, RAIN, TEST_SCENARIO, THERMAL_COLUMNS, TRAIN_SCENARIOS,
    baseline_paths, calendar_layout, checked_inputs, equivalent_annual_indices, history_for, indices_xclim,
    projected_calendar, read, safe_workers, tile_files, write_indices, write_json,
)
from climx_native import sampled_score as official_score
from prepare_v7 import region_grid
from region_initialization import apply as initialize, fit_region_gate
from run_native_v10 import INPUT
from start_state import LEAD_DAYS
from temperature_check import MonthBlend

V11 = WORK / "improvement-v11" / "bias-model"
V12 = WORK / "improvement-v12"
OLD_TEMPERATURE = "regional-bias-shrunk"
OLD_RAIN = "wet-season"
CODE = ("weather_quantiles.py", "quantile_weather.py", "run_quantile.py")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def record(path, data):
    pending = path.with_suffix(".tmp.json")
    write_json(pending, data)
    pending.replace(path)


def baseline(case, rows):
    if case == TEST_SCENARIO:
        thermal = V11 / "native-v11"
        rain = V12 / "native-v12"
    else:
        thermal = V11 / f"validation-{case}"
        rain = V12 / "validation" / case
    temperature = tile_files(thermal, OLD_TEMPERATURE, rows)[list(THERMAL_COLUMNS)]
    precipitation = tile_files(rain, OLD_RAIN, rows)
    return xr.merge([temperature, precipitation], join="exact")[list(CLIMX_INDEX_COLUMNS)]


def matching(case, folder, rows):
    jobs, config = checked_inputs(case, folder, rows)
    documented = read(V12 / "paired-validation.json")["configuration"]
    if case != TEST_SCENARIO:
        original = documented[case]
        comparable = ("latitude_indices", "longitude_indices", "train", "members", "batch", "release", "donor_sources")
        if any(config[key] != original[key] for key in comparable) or set(config["tile_rows"]) - set(original["tile_rows"]):
            raise ValueError("The experiment does not match V12's validation fold")
    stage = "native" if case == TEST_SCENARIO else "sample"
    config.update(
        used_latitude_indices=np.concatenate([job.core.latitude_slots for job in jobs]).tolist(),
        initialized_weather={name: digest(INPUT / f"{name}-2015.npy") for name in config["train"]},
        daily_quantile_sources={f"{name}/{field}": read(CACHE / stage / name / f"{field}.json")
                                for name in (HISTORY, *config["train"]) for field in FIELDS},
        code_sha256={name: digest(HERE / name) for name in CODE},
        v12_validation_sha256=digest(V12 / "paired-validation.json"),
    )
    return jobs, config


def run_tile(job, gates, index_years):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    path, receipt = tile.output / f"{stem}-{LABEL}.nc", tile.output / f"{stem}-check.json"
    if path.is_file() and receipt.is_file():
        return read(receipt)
    start = time.monotonic()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    blend = MonthBlend.create(Months.from_calendar(layout[0], layout[2]))
    coordinates = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    learned = prepare(tile)
    rows, cols = tile.latitude_slots, tile.longitude_slots
    initial_bank = {case: np.load(INPUT / f"{case}-2015.npy", mmap_mode="r")[:, :, rows[:, None], cols]
                    for case in tile.training}
    initial_grid = region_grid()[0][rows[:, None], cols]
    indices_xclim._PERCENTILE_CACHE.clear()
    historic = history_for(tile)
    fitted = time.monotonic() - start
    members = tile.options[0].members
    total = None
    for first in range(0, members, tile.batch):
        forecast = weather_batch(tile, learned, layout, blend, first)
        initial_day = {name: values[:, :LEAD_DAYS] for name, values in forecast.items()}
        initial_day = initialize(initial_day, first, initial_bank, gates, initial_grid, members)
        for name, values in initial_day.items():
            forecast[name][:, :LEAD_DAYS] = values
        if not all(np.isfinite(values).all() for values in forecast.values()) or np.min(forecast["pr"]) < 0.:
            raise ValueError("The transported daily forecast contains invalid weather")
        daily = xr.Dataset({name: (DIMENSIONS, values) for name, values in forecast.items()}, coords=coordinates)
        annually = equivalent_annual_indices(daily, historic, group_years=index_years)
        tally = annually.fillna(0).astype(np.float64).sum("realization")
        total = tally if first == 0 else total + tally
    out = (total / members).astype(np.float32)[list(CLIMX_INDEX_COLUMNS)]
    write_indices(out.transpose("time", "lat", "lon"), path)
    data = {"target": tile.target, "row": tile.first_row, "training": list(tile.training), "members": members,
            "index_years": index_years, "fit_seconds": fitted, "seconds": time.monotonic() - start}
    record(receipt, data)
    return data


def evaluate(case, folder, config, partial):
    rows = config["tile_rows"]
    grid = tuple(np.asarray(config[name]) for name in ("used_latitude_indices", "longitude_indices"))
    prediction = tile_files(folder, LABEL, rows)
    truth = tile_files(baseline_paths(case)[-1], "truth", rows)
    old = baseline(case, rows)
    if partial:
        from run_temperature import sampled_score
        score = sampled_score
    else:
        score = official_score
    initial = score(truth, old, *grid)
    projected = score(truth, prediction, *grid)
    if not partial:
        verified = read(V12 / "paired-validation.json")["scores"][case][OLD_RAIN]
        for name, points in initial.items():
            np.testing.assert_allclose(points, verified[name], atol=3.e-10, rtol=0.)
    first = {name: (projected if name in THERMAL_COLUMNS else initial)[name] for name in CLIMX_INDEX_COLUMNS}
    second = {name: (projected if name in RAIN else initial)[name] for name in CLIMX_INDEX_COLUMNS}
    for combination in (first, second):
        combination["nNSE"] = float(np.mean(list(combination.values())))
    result = {"v12": initial, LABEL: projected, "new-temperature": first, "new-rain": second}
    for method, points in result.items():
        print(case, method, {name: points[name] for name in ("nNSE", "FD", "TR", "WSDI", "CDD", "R95p", "Rx5day")},
              flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*TRAIN_SCENARIOS, TEST_SCENARIO, "validate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--index-years", type=int)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count")
    names = TRAIN_SCENARIOS if args.case == "validate" else (args.case,)
    folders, settings, runs, gates = {}, {}, {}, {}
    for case in names:
        folder = (args.out / case if args.case == "validate" else args.out).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        jobs, config = matching(case, folder, args.rows)
        config["index_years_used"] = args.index_years or config["index_years"]
        seal = folder / "configuration.json"
        if seal.exists() and read(seal) != config:
            raise ValueError("Existing tiles belong to a different weather experiment")
        record(seal, config)
        folders[case], settings[case], runs[case] = folder, config, jobs
        gates[case] = fit_region_gate(jobs[0].core.training, INPUT)
    started = time.monotonic()
    dispatch = [item for row in zip(*runs.values(), strict=True) for item in row]
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        queue = [pool.submit(run_tile, job, gates[job.core.target], settings[job.core.target]["index_years_used"])
                 for job in dispatch]
        for number, future in enumerate(as_completed(queue), 1):
            print(number, "/", len(queue), future.result(), flush=True)
    scores = {case: evaluate(case, folders[case], settings[case], args.rows is not None)
              for case in names if case != TEST_SCENARIO}
    record(args.out / "run.json", {"configuration": settings, "scores": scores,
                                  "elapsed_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
