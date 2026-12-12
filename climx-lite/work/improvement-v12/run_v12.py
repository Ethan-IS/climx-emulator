"""Run native ClimX rainfall emulation and compare it against the matched V11 folds."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from rain_inputs import CACHE, HERE, HISTORY, WORK
from seasonal_rain import CALENDAR, MODES, RECENT, daily_calendar, fit
from run_v11 import (
    CLIMX_INDEX_COLUMNS, DIMENSIONS, Months, RAIN, TEST_SCENARIO, TRAIN_SCENARIOS, baseline_paths,
    calendar_layout, checked_inputs, equivalent_annual_indices, history_for, indices_xclim,
    projected_calendar, read, safe_workers, tile_files, write_indices, write_json,
)
from calibrate_spells import adjust
from climx_native import sampled_score as official_score
from rain_spells import seasons, summarize
from run_v9 import rain_baseline
from temperature_check import MonthBlend

V11 = "regional-bias-shrunk"
V11_ROOT = WORK / "improvement-v11" / "bias-model"
PILOT = WORK / "improvement-v11" / "followup" / "daily-rain"
RUNTIME = ("rain_inputs.py", "seasonal_rain.py", "run_v12.py")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_record(path, value):
    temporary = path.with_suffix(".pending.json")
    write_json(temporary, value)
    temporary.replace(path)


def control(case):
    return V11_ROOT / ("native-v11" if case == TEST_SCENARIO else f"validation-{case}")


def matched(case, output, rows, modes, index_years):
    jobs, config = checked_inputs(case, output, rows)
    previous = read(control(case) / "run.json")["configuration"]
    same = ("train", "fitted_gmst_from", "donor_sources", "members", "batch", "daily_projection",
            "latitude_indices", "longitude_indices", "release")
    if any(config[key] != previous[key] for key in same) or not set(config["tile_rows"]).issubset(previous["tile_rows"]):
        raise ValueError("V12 needs the same weather splits and geometry as V11")
    if case in config["train"] or case in config["donor_sources"]:
        raise ValueError("A held-out scenario entered training")
    archive = {key: read(CACHE / key / "source.json") for key in (HISTORY, *config["train"])}
    if any(value["release"] != config["release"] for value in archive.values()):
        raise ValueError("Rain statistics were staged from a different organizer release")
    config.update(modes=list(modes), used_latitude_indices=np.concatenate([job.core.latitude_slots for job in jobs]).tolist(),
                  v11_control=digest(control(case) / "run.json"), rain_archives=archive,
                  rain_sources={key: digest(HERE / key) for key in RUNTIME},
                  index_years_used=index_years or config["index_years"])
    return jobs, config


def run_tile(job, modes, replay, index_years):
    tile = job.core
    stem = f"tile-{tile.first_row:03d}"
    marker = tile.output / f"{stem}-check.json"
    destinations = {name: tile.output / f"{stem}-{name}.nc" for name in modes}
    if marker.is_file() and all(path.is_file() for path in destinations.values()):
        receipt = read(marker)
        if not replay or receipt["exact_rain_replay"]:
            return receipt
    began = time.monotonic()
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    seasonal = layout[0] * 4 + seasons(layout[2])
    monthly = months.daily_slots
    run_calendar = CALENDAR in modes
    prepared = rain_baseline(job, layout, months)
    members = tile.options[0].members
    windows = range(0, members, tile.batch)
    observed = {}
    streams = (("seasonal", seasonal, 86 * 4),)
    if run_calendar:
        streams += (("monthly", monthly, 86 * 12),)
    for first in windows:
        raw = prepared(first)
        for name, slots, length in streams:
            summary = summarize(raw, slots, length)
            if first == 0:
                observed[name] = summary
            else:
                observed[name] += summary
    rain, previous, _ = fit(tile, observed.pop("seasonal"), members, "seasonal",
                            with_replay=replay and tile.target == TEST_SCENARIO)
    if run_calendar:
        by_month, _, phases = fit(tile, observed.pop("monthly"), members, "monthly")
        calendar_blend = MonthBlend.create(months)
    learned = time.monotonic() - began
    names = list(modes)
    compare_to = None
    if replay and tile.target == TEST_SCENARIO:
        compare_to = "v11"
    if replay and tile.target != TEST_SCENARIO and RECENT not in names:
        compare_to = RECENT
    if compare_to is not None:
        names.append(compare_to)
    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)
    coordinates = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    totals = {}
    for first in windows:
        raw = prepared(first)
        base = adjust(raw, seasonal, rain, 1., 1.)
        for name in names:
            if name == CALENDAR:
                weather = daily_calendar(raw, base, by_month, phases, calendar_blend)
            elif name == "v11":
                weather = adjust(raw, seasonal, previous, 1., 1.)
            else:
                weather = base
            if not np.isfinite(weather).all() or np.min(weather) < 0.:
                raise ValueError(f"Invalid precipitation in {name} at native row {tile.first_row}")
            daily = xr.Dataset({"pr": (DIMENSIONS, weather)}, coords=coordinates)
            annual = equivalent_annual_indices(daily, history, group_years=index_years, columns=RAIN)
            total = annual.fillna(0).astype(np.float64).sum("realization")
            totals[name] = total if first == 0 else totals[name] + total
    with xr.open_dataset(control(tile.target) / f"{stem}-{V11}.nc") as reference:
        original = reference[list(RAIN)]
        later = dict((name, (value / members).astype(np.float32).isel(time=slice(1, None))) for name, value in totals.items())
        if replay and tile.target == TEST_SCENARIO:
            xr.testing.assert_equal(later["v11"], original.isel(time=slice(1, None)))
        if replay and tile.target != TEST_SCENARIO:
            with xr.open_dataset(PILOT / tile.target / f"{stem}-{RECENT}.nc") as previous_rain:
                xr.testing.assert_equal(later[RECENT], previous_rain.isel(time=slice(1, None)))
        for name, destination in destinations.items():
            merged = xr.concat([original.isel(time=[0]), later[name]], dim="time")
            write_indices(merged[list(RAIN)].transpose("time", "lat", "lon"), destination)
    record = {"row": tile.first_row, "target": tile.target, "training": list(tile.training),
              "exact_rain_replay": replay, "index_years_used": index_years,
              "fit_seconds": learned, "seconds": time.monotonic() - began}
    write_record(marker, record)
    return record


def compare(case, output, settings):
    rows = settings["tile_rows"]
    latitude, longitude = (np.asarray(settings[key]) for key in ("used_latitude_indices", "longitude_indices"))
    original = tile_files(control(case), V11, rows)
    truth = tile_files(baseline_paths(case)[-1], "truth", rows)
    forecasts = {"v11": original}
    modes = dict.fromkeys((RECENT, *settings["modes"]))
    for name in modes:
        directory = output if name in settings["modes"] else PILOT / case
        rain = tile_files(directory, name, rows)
        forecasts[name] = xr.merge([original.drop_vars(list(RAIN)), rain], join="exact")[list(CLIMX_INDEX_COLUMNS)]
        xr.testing.assert_equal(forecasts[name].isel(time=[0]), original.isel(time=[0]))
    evaluation = {name: official_score(truth, prediction, latitude, longitude) for name, prediction in forecasts.items()}
    older = read(PILOT / "comparison.json")["folds"][case]
    for name in ("v11", RECENT):
        for field, score in evaluation[name].items():
            np.testing.assert_allclose(score, older[name][field], atol=3.e-10, rtol=0.)
    for name, scores in evaluation.items():
        scores["rain_average"] = float(np.mean([scores[field] for field in RAIN]))
        print(case, name, scores["rain_average"], scores["nNSE"], flush=True)
    return evaluation


def import_tiles(source, output, full):
    cached = read(source / "configuration.json")
    identity = {"tile_rows", "used_latitude_indices", "modes"}
    if (any(value != cached[key] for key, value in full.items() if key not in identity)
            or not set(cached["tile_rows"]).issubset(full["tile_rows"])
            or not set(full["modes"]).issubset(cached["modes"])):
        raise ValueError("Seed tiles do not use the same model and data")
    for row in cached["tile_rows"]:
        stem = f"tile-{row:03d}"
        receipt = source / f"{stem}-check.json"
        if receipt.is_file():
            for suffix in (*(f"{mode}.nc" for mode in full["modes"]), "check.json"):
                name = f"{stem}-{suffix}"
                path = output / name
                if not path.is_file():
                    path.hardlink_to(source / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("validate", TEST_SCENARIO))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=[CALENDAR])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--replay-rows", nargs="*", type=int, default=[])
    parser.add_argument("--index-years", type=int)
    parser.add_argument("--seed-from", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    if args.task == "validate" and args.rows:
        parser.error("Use the complete matched sample for holdout comparisons")
    if len(args.modes) != len(set(args.modes)):
        parser.error("The mode list contains a duplicate")
    output = args.out.resolve()
    outputs, configs, batches = {}, {}, {}
    cases = TRAIN_SCENARIOS if args.task == "validate" else (TEST_SCENARIO,)
    for case in cases:
        folder = output / case if args.task == "validate" else output
        folder.mkdir(parents=True, exist_ok=True)
        jobs, settings = matched(case, folder, args.rows, args.modes, args.index_years)
        stamp = folder / "configuration.json"
        if stamp.is_file() and read(stamp) != settings:
            raise ValueError("Existing results use different V12 settings")
        write_record(stamp, settings)
        if args.task == TEST_SCENARIO:
            for previously_run in args.seed_from:
                import_tiles(previously_run, folder, settings)
        outputs[case], configs[case], batches[case] = folder, settings, jobs
    began = time.monotonic()
    jobs = [job for wave in zip(*batches.values(), strict=True) for job in wave]
    with ProcessPoolExecutor(max_workers=safe_workers(args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        handles = [pool.submit(run_tile, job, tuple(args.modes), job.core.first_row in args.replay_rows,
                               configs[job.core.target]["index_years_used"]) for job in jobs]
        for count, result in enumerate(as_completed(handles), 1):
            record = result.result()
            if len(jobs) < 30 or count in (1, len(jobs)) or count % 4 == 0 or record["exact_rain_replay"]:
                print(count, "/", len(jobs), record, flush=True)
    scores = {case: compare(case, outputs[case], configs[case]) for case in cases} if args.task == "validate" else {}
    history = {"configuration": configs if args.task == "validate" else configs[TEST_SCENARIO],
               "scores": scores, "elapsed_seconds": time.monotonic() - began}
    write_record(output / "run.json", history)


if __name__ == "__main__":
    main()
