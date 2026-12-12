"""Evaluate or build a native ClimX daily correction on the verified V7 ensemble."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path[:0] = [str(WORK / "improvement-v7"), str(WORK / "improvement-v7/follow-up")]

from run_v7 import (
    CLIMX_INDEX_COLUMNS, DIMENSIONS, RAIN, TEMPERATURE, TEST_SCENARIO, Months, calendar_layout,
    equivalent_annual_indices, files_to_dataset, history_for, indices_xclim, jobs_for, native_reference,
    projected_calendar, sampled_score, skill_summary, write_indices, write_json,
)
from temperature_check import MonthBlend, fit_baseline
from prepare_v8 import CACHE
from history_temperature import MODES, daily_shifts


BASE = "v7"
RAIN_MODES = ("circulation", "circulation-heavy")
THERMAL_COLUMNS = tuple(name for name in CLIMX_INDEX_COLUMNS if name not in RAIN)
FIXED = ("target", "release", "train", "forcing_only_training", "ancillary_training",
         "latitude_indices", "longitude_indices", "members", "batch", "tile_size", "daily_projection",
         "reference_sha256", "rain_training")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historical_weather(job, layout, months):
    original = fit_baseline(job, layout, months)
    blend = MonthBlend.create(months)
    shift = daily_shifts(job.core)

    def generate(first: int, names: tuple[str, ...]):
        raw = original(first)
        for name in names:
            if name == BASE:
                yield name, raw
                continue
            corrected = {field: np.empty_like(values) for field, values in raw.items()}
            for first_day in range(0, raw["tas"].shape[1], 730):
                dates = slice(first_day, first_day + 730)
                for field in TEMPERATURE:
                    corrected[field][:, dates] = raw[field][:, dates] + blend.apply(shift[name][field], dates)
            np.minimum(corrected["tasmin"], corrected["tas"], out=corrected["tasmin"])
            np.maximum(corrected["tasmax"], corrected["tas"], out=corrected["tasmax"])
            yield name, corrected

    return generate


def run_tile(job, reference: Path, variants: tuple[str, ...], component: str) -> dict:
    tile = job.core
    started = time.monotonic()
    stem = f"tile-{tile.first_row:03d}"
    names = (*variants, BASE) if job.replay else variants
    paths = {name: tile.output / f"{stem}-{name}.nc" for name in names}
    receipt = tile.output / f"{stem}-check.json"
    if receipt.is_file() and all(path.is_file() for path in paths.values()):
        return read(receipt)
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    columns = THERMAL_COLUMNS if component == "temperature" else RAIN
    if component == "temperature":
        generate = historical_weather(job, layout, months)
    else:
        from rain_context import rain_weather
        generate = rain_weather(job, reference, layout, months)

    fit = time.monotonic() - started
    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)
    coords = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    members = tile.options[0].members
    totals = {}
    for first in range(0, members, tile.batch):
        for name, fields in generate(first, names):
            if not all(np.isfinite(values).all() for values in fields.values()):
                raise ValueError(f"Non-finite daily weather in {name}")
            if component == "rain" and np.any(fields["pr"] < 0):
                raise ValueError(f"Negative daily rain in {name}")
            daily = xr.Dataset({field: (DIMENSIONS, value) for field, value in fields.items()}, coords=coords)
            indices = equivalent_annual_indices(daily, history, group_years=tile.index_years, columns=columns)
            value = indices.fillna(0).astype(np.float64).sum("realization")
            totals[name] = value if first == 0 else totals[name] + value
            del indices, daily, fields
    for name, total in totals.items():
        forecast = (total / members).astype(np.float32)
        if name == BASE:
            with xr.open_dataset(reference / f"{stem}-{BASE}.nc") as expected:
                xr.testing.assert_equal(forecast[list(columns)], expected[list(columns)])
        else:
            write_indices(forecast, paths[name])
    if job.replay:
        write_indices((totals[BASE] / members).astype(np.float32), paths[BASE])
    result = {"row": tile.first_row, "exact_v7_replay": job.replay, "fit_seconds": fit,
              "elapsed_seconds": time.monotonic() - started}
    write_json(receipt, result)
    return result


def safe_workers(limit: int) -> int:
    if sys.platform != "darwin":
        return limit
    pages = subprocess.check_output(["vm_stat"], text=True)
    page = re.search(r"page size of (\d+) bytes", pages)
    wired = re.search(r"Pages wired down:\s+(\d+)\.", pages)
    if not page or not wired:
        return min(limit, 2)
    memory = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
    available = memory - int(page.group(1)) * int(wired.group(1))
    gib = 1024 ** 3
    return max(1, min(limit, int((available - 8 * gib) // (4 * gib))))


def score(directory: Path, original: Path, config: dict, modes: tuple[str, ...]) -> dict:
    case = config["target"]
    tiles = len(config["tile_rows"])
    old = files_to_dataset(original, BASE, tiles)
    truth = files_to_dataset(WORK / "improvement-v4" / f"native-{case}", "truth", tiles)
    row, col = map(np.asarray, (config["latitude_indices"], config["longitude_indices"]))
    values = {BASE: sampled_score(truth, old, row, col)}
    pairs = read(original / "run.json")["scores"][BASE]
    np.testing.assert_allclose([values[BASE][key] for key in pairs], list(pairs.values()), atol=1e-12, rtol=0.)
    for mode in modes:
        new = files_to_dataset(directory, mode, tiles)
        compared = xr.merge([old.drop_vars(list(new.data_vars)), new], join="exact")[list(CLIMX_INDEX_COLUMNS)]
        values[mode] = sampled_score(truth, compared, row, col)
        print(f"{case} {mode}: {skill_summary(values[mode])}", flush=True)
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("temperature", "rain"))
    parser.add_argument("target", choices=("ssp126", "ssp370", TEST_SCENARIO))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-v6", type=Path)
    parser.add_argument("--reference-v7", type=Path)
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--rows", nargs="+", type=int)
    parser.add_argument("--replay-rows", type=int, nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    started = time.monotonic()
    allowed = MODES if args.component == "temperature" else RAIN_MODES
    selected = tuple(args.variants or allowed)
    if args.workers < 1 or len(set(selected)) != len(selected) or not set(selected) <= set(allowed):
        parser.error("Expected positive worker counts and distinct variants of this component")
    native_final = args.target == TEST_SCENARIO
    prior_v6 = "native-final" if native_final else f"extended-{args.target}"
    prior_v7 = "native-final" if native_final else f"validation-{args.target}"
    args.reference = (args.reference_v6 or WORK / "improvement-v6" / prior_v6).resolve()
    previous = (args.reference_v7 or WORK / "improvement-v7" / prior_v7).resolve()
    original = read(previous / "configuration.json")
    for file, expected in original["new_sources"].items():
        if digest(WORK / "improvement-v7" / file) != expected:
            raise ValueError(f"The V7 forecast source changed: {file}")
    args.variants, args.index_years, args.full_weather = [BASE], 20, False
    jobs, current = jobs_for(args, native_reference(args.reference))
    if any(original[name] != current[name] for name in FIXED) or original["variants"][0] != BASE:
        raise ValueError("The entire V7 weather model must be used as the reference")
    files = ("run_v8.py", "history_temperature.py", "prepare_v8.py") if args.component == "temperature" else (
        "run_v8.py", "rain_context.py")
    sources = {str((HERE / file).relative_to(WORK)): digest(HERE / file) for file in files}
    if args.component == "temperature":
        reused = "improvement-v7/follow-up/temperature_check.py"
        sources[reused] = digest(WORK / reused)
    config = {**current, "component": args.component, "candidates": list(selected),
              "v7_reference_sha256": digest(previous / "configuration.json"), "v8_sources": sources}
    if args.component == "temperature":
        config["historical_source"] = read(CACHE / "configuration.json")
    config["v7_reference"] = str(previous.relative_to(WORK)) if previous.is_relative_to(WORK) else str(previous)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "configuration.json"
    if manifest.is_file() and read(manifest) != config:
        raise ValueError("Existing tiles belong to a different V8 experiment")
    write_json(manifest, config)
    todo = iter(jobs)
    done = 0
    while done < len(jobs):
        workers = safe_workers(args.workers)
        wave = [next(todo) for _ in range(min(workers, len(jobs) - done))]
        with ProcessPoolExecutor(max_workers=len(wave), mp_context=multiprocessing.get_context("spawn")) as pool:
            running = [pool.submit(run_tile, job, previous, selected, args.component) for job in wave]
            for task in as_completed(running):
                done += 1
                print(f"{args.target} {args.component} {done}/{len(jobs)} tiles {task.result()}", flush=True)
    output = {"configuration": config, "elapsed_seconds": time.monotonic() - started}
    if not args.rows and not native_final:
        output["scores"] = score(args.out, previous, config, selected)
    write_json(args.out / "run.json", output)


if __name__ == "__main__":
    main()
