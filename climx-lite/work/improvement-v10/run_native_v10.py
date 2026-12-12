"""Build the native SSP2-4.5 initialization candidates with existing verified weather."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from compare_v10 import INITIAL, REGIONAL
from run_temperature import (
    CLIMX_INDEX_COLUMNS, DIMENSIONS, HERE, Months, TEST_SCENARIO, V8, WORK, calendar_layout,
    equivalent_annual_indices, historical_weather, history_for, indices_xclim, matched_jobs,
    projected_calendar, read, safe_workers, write_indices, write_json,
)
from run_v9 import base_parameters, rain_baseline
from calibrate_spells import adjust
from initial_baseline import fitting_first_year
from native_inputs import SAMPLE_LAT, SAMPLE_LON
from prepare_v7 import region_grid
from rain_spells import seasons
from region_initialization import apply, fit_region_gate
from start_state import FIELDS, fit_gate, stage_source, weather_bank

INPUT = HERE / "start-weather"
CODE = ("run_native_v10.py", "initial_baseline.py", "start_state.py", "region_initialization.py")


def band_gate(tile):
    shapes = []
    for first in range(0, len(SAMPLE_LAT), 6):
        calibration = replace(tile, latitude_slots=SAMPLE_LAT[first:first + 6], longitude_slots=SAMPLE_LON)
        training, typical = weather_bank(calibration, INPUT)
        rates = fit_gate(training, typical, FIELDS)
        shapes.append(np.stack([rates[field] for field in FIELDS]))
    return np.stack(shapes, axis=1)


def select_bands(latitude, longitude):
    nearest = np.abs(latitude[:, None] - SAMPLE_LAT[None, :]).argmin(axis=1)
    return np.broadcast_to((nearest // 6)[:, None], (len(latitude), len(longitude)))


def run_tile(job, modes, gates, replay, slow):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    directory = tile.output
    paths = {mode: directory / f"{stem}-{mode}.nc" for mode in modes}
    receipt = directory / f"{stem}-check.json"
    if receipt.is_file() and all(path.is_file() for path in paths.values()):
        return read(receipt)
    began = time.monotonic()
    indices_xclim._PERCENTILE_CACHE.clear()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    history = history_for(tile)
    year = slice(0, 365)
    coords = {"time": calendar.values[year], "lat": tile.latitude, "lon": tile.longitude}
    lat, lon = tile.latitude_slots, tile.longitude_slots
    selectors = {
        INITIAL: select_bands(lat, lon),
        REGIONAL: region_grid()[0][lat[:, None], lon],
    }
    bank = {case: np.load(INPUT / f"{case}-2015.npy", mmap_mode="r")[:, :, lat[:, None], lon]
            for case in tile.training}
    if slow:
        thermal = historical_weather(job, layout, months)
        raw_rain = rain_baseline(job, layout, months)
        slots = layout[0] * 4 + seasons(layout[2])
        rain = base_parameters(job, raw_rain, slots, job.reference)
    else:
        baseline = fitting_first_year(job, layout, months)
    fit_time = time.monotonic() - began
    totals = {}
    count = tile.options[0].members
    for first in range(0, count, tile.batch):
        if slow:
            _, temperature = next(thermal(first, (V8,)))
            weather = {name: values[:, year].copy() for name, values in temperature.items()}
            weather["pr"] = adjust(raw_rain(first)[:, :367].copy(), slots[:367], rain, 1., 1.)[:, year].copy()
        else:
            weather = baseline.pop(first)
        changed = {mode: apply(weather, first, bank, gates[mode], selectors[mode], count) for mode in modes}
        if replay:
            changed["v8"] = weather
        for mode, fields in changed.items():
            if not all(np.isfinite(value).all() for value in fields.values()) or np.min(fields["pr"]) < 0.:
                raise ValueError(f"Invalid initial-state forecast in {mode}")
            dataset = xr.Dataset({name: (DIMENSIONS, value) for name, value in fields.items()}, coords=coords)
            predicted = equivalent_annual_indices(dataset, history)
            subtotal = predicted.fillna(0).astype(np.float64).sum("realization")
            totals[mode] = subtotal if mode not in totals else totals[mode] + subtotal
    source = WORK / "improvement-v8" / "assembled-tiles" / f"{stem}-v8.nc"
    with xr.open_dataset(source) as reference:
        if replay:
            verified_model = (totals.pop("v8") / count).astype(np.float32)[list(CLIMX_INDEX_COLUMNS)]
            xr.testing.assert_equal(reference.isel(time=[0])[list(CLIMX_INDEX_COLUMNS)], verified_model)
        for mode, sums in totals.items():
            first_year = (sums / count).astype(np.float32)[list(CLIMX_INDEX_COLUMNS)]
            # The second and later years use exactly the V8 daily emulator.
            projected = xr.concat([first_year, reference.isel(time=slice(1, None))[list(CLIMX_INDEX_COLUMNS)]],
                                  dim="time").transpose("time", "lat", "lon")
            write_indices(projected, paths[mode])
    item = {"row": tile.first_row, "fit_seconds": fit_time, "seconds": time.monotonic() - began,
            "exact_first_year_v8_replay": replay, "slow_independent_daily_replay": slow}
    write_json(receipt, item)
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=(INITIAL, REGIONAL), default=[INITIAL, REGIONAL])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--replay-rows", nargs="*", type=int, default=[])
    parser.add_argument("--slow", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out.resolve()
    jobs, config = matched_jobs(TEST_SCENARIO, output, rows=args.rows)
    for case in config["train"]:
        if not (INPUT / f"{case}-2015.npy").is_file():
            stage_source(case, INPUT)
    first = jobs[0].core
    builders = {INITIAL: lambda: band_gate(first), REGIONAL: lambda: fit_region_gate(first.training, INPUT)}
    gates = {name: builders[name]() for name in args.modes}
    build_time = time.monotonic()
    config.update(
        modes=args.modes,
        used_latitude_indices=np.concatenate([job.core.latitude_slots for job in jobs]).tolist(),
        gate_sha256={name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in gates.items()},
        new_sources={file: hashlib.sha256((HERE / file).read_bytes()).hexdigest() for file in CODE},
        start_sources={case: hashlib.sha256((INPUT / f"{case}-2015.npy").read_bytes()).hexdigest()
                       for case in config["train"]},
        slow_independent_daily_replay=args.slow,
    )
    manifest = output / "configuration.json"
    if manifest.is_file() and read(manifest) != config:
        raise ValueError("Existing native tiles belong to a different run")
    write_json(manifest, config)
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        active = [pool.submit(run_tile, job, tuple(args.modes), gates, job.core.first_row in args.replay_rows, args.slow)
                  for job in jobs]
        for count, task in enumerate(as_completed(active), 1):
            receipt = task.result()
            if count == 1 or count % 4 == 0 or count == len(jobs) or receipt["exact_first_year_v8_replay"]:
                print(f"native initial-state {count}/{len(jobs)} {receipt}", flush=True)
    write_json(output / "run.json", {"configuration": config, "elapsed_seconds": time.monotonic() - build_time})


if __name__ == "__main__":
    main()
