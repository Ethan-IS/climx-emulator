"""Probe daily-field variants on the official lightweight scenarios while native files transfer."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import xarray as xr

from native_inputs import DONOR_YEARS, THERMAL, WORK, monthly_statistics
from climx_analog import (
    TRAIN_SCENARIOS, VARIABLES, area_mean, annual_indices, load_local,
    official_file, score_indices, skill_summary, write_json,
)
from climx_native import Tile
from future_model import VARIANTS, analog_plan, learn_gmst
from future_runner import Job, accumulate_indices


def stage(folder: Path, source: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in TRAIN_SCENARIOS:
        target = folder / name
        target.mkdir(exist_ok=True)
        if (target / "manifest.json").is_file():
            continue
        with xr.open_dataset(official_file(source, f"train_{name}")) as raw:
            weather = raw.isel(forcing_scenario=0, drop=True)
            years, months = weather.time.dt.year.values, weather.time.dt.month.values
            month_boundaries = np.r_[0, np.flatnonzero(np.diff(months)) + 1, len(months)]
            for variable in VARIABLES:
                field = weather[variable].values
                monthly = [
                    np.stack(monthly_statistics(field[first:last], variable), axis=-1)
                    for first, last in zip(month_boundaries[:-1], month_boundaries[1:])
                ]
                np.save(target / f"{variable}_monthly.npy", np.stack(monthly).reshape(86, 12, *monthly[0].shape))
                np.save(target / f"{variable}_analog.npy", np.stack([field[years == year] for year in DONOR_YEARS]))
            write_json(target / "manifest.json", {"latitude": weather.lat.values.tolist(),
                                                  "longitude": weather.lon.values.tolist()})
    if not (folder / "native-historical-gmst.npz").exists():
        with xr.open_dataset(official_file(source, "hist_train_1932_2014")) as weather:
            mean = area_mean(weather.tas.isel(forcing_scenario=0)).groupby("time.year").mean().load()
            np.savez(folder / "native-historical-gmst.npz", years=mean.year.values, temperature=mean.values)


def compare(args: tuple[str, Path, Path]) -> dict:
    target, folder, source = args
    training = tuple(name for name in TRAIN_SCENARIOS if name != target)
    data = load_local(source)
    state = learn_gmst(training, target, native=folder, lite=source)
    plans = {"fixed": analog_plan(state, training, 12, matched=False),
             "matched": analog_plan(state, training, 12, matched=True)}
    ix = tuple(range(data.history.sizes["lat"]))
    iy = tuple(range(data.history.sizes["lon"]))
    tile = Tile(folder, folder, folder, target, ix, iy, 0, False, 2, .65)
    variants = VARIANTS
    job = Job(tile, training, state, plans, variants, False, False)
    results, _ = accumulate_indices(job, data.inputs[target].time, data.history, statistics_root=folder)
    with xr.open_dataset(WORK / "improvement/lite-validation-16" / f"{target}_lite_truth_indices.nc") as observed:
        truth = observed.load()
    scores = {name: score_indices(truth, prediction) for name, prediction in results.items()}
    summary = {name: skill_summary(points) for name, points in scores.items()}
    print(target, summary, flush=True)
    return {"scenario": target, "scores": scores, "summary": summary}


def main() -> None:
    folder = Path(sys.argv[1])
    source = WORK / "data/lite"
    stage(folder, source)
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(compare, [(target, folder, source) for target in TRAIN_SCENARIOS]))
    write_json(folder / "lite-probe.json", {r["scenario"]: r for r in results})


if __name__ == "__main__":
    main()
