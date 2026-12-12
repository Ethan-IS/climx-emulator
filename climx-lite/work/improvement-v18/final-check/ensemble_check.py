"""Retrospective V18 ensemble and temperature-threshold check. No submission generation."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
import multiprocessing
import sys
import time

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
V18 = HERE.parent
sys.path.insert(0, str(V18))
from run_rain import inherited as precipitation
from v18_reference import (
    ARCHIVE, CLIMX_INDEX_COLUMNS, LOWER, RAIN, THERMAL, TRAIN_SCENARIOS, UPPER,
    baseline_paths, control, digest, geography, official_score, read, record,
    sampled_score, tile_files,
)
from run_joint import (
    DIMENSIONS, FINAL, MonthBlend, Months, calendar_layout, equivalent_annual_indices,
    fit_locations, history_for, indices_xclim, inherited, projected_calendar, supported_years,
    temperature_response, write_indices,
)
from run_temperature import matched_jobs, rnNSE
from model_v3 import plan_members
from day_thresholds_v15 import low_warming_weight
from seasonal_transition import fit, SLOW_TRANSITION
from seasonal_bias_native import SOURCE

LABEL = "location"
GUARD = "guard"
CANDIDATES = (LABEL, GUARD)
REVIEW = V18 / "joint-support-validation"
FROZEN = read(HERE.parents[3] / "outputs" / "ClimX-V18" / "V18-paired-validation.json")
CUTOFF = FROZEN["selected"]["thermal"]["minimum_support"]
VARS = ("tasmin", "tas", "tasmax")


def selection(offset):
    start_lat, start_lon, step = offset
    return np.arange(start_lat, 48, step), np.arange(start_lon, 72, step)


def setup(case, count, folder, offset):
    source, _ = matched_jobs(case, folder)
    job = source[0]
    tile = job.core
    assert case not in tile.training and tile.state.holdout_observed is None
    if set(tile.training) != set(TRAIN_SCENARIOS) - {case}:
        raise ValueError("Held-out training scenario mismatch")
    strategy = replace(tile.options[0], members=count)
    plan = plan_members(tile.state, tile.training, strategy)
    assert len(plan.entries) == count == len(set(plan.entries))
    assert not any(scenario == case for scenario, _ in plan.entries)
    all_lats = np.concatenate([j.core.latitude for j in source])
    all_rows = np.concatenate([j.core.latitude_slots for j in source])
    rows, cols = selection(offset)
    core = replace(tile, options=(strategy,), plans={strategy.name: plan},
                   latitude=all_lats[rows], latitude_slots=all_rows[rows],
                   longitude=tile.longitude[cols], longitude_slots=tile.longitude_slots[cols])
    return replace(job, core=core), plan


def simulate(case, count, folder, offset, partition):
    started = time.monotonic()
    identifier = f"{case}-{count}"
    job, plan = setup(case, count, folder, offset)
    tile = job.core
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)
    lat, lon = tile.latitude, tile.longitude
    dates = np.arange(365, len(calendar))
    coords = {"time": calendar.values[dates], "lat": lat, "lon": lon}
    all_coords = dict(coords, time=calendar.values)
    weather_support = supported_years(tile)
    support = float(weather_support[1:-1].mean())
    assert np.isclose(support, FROZEN["selected"]["thermal"]["support_by_holdout"][case])
    enabled = support >= CUTOFF
    support_by_day = weather_support[layout[0][dates], None, None]
    bias = SOURCE / case / f"{case}-monthly-curvature.npz"
    config = read(REVIEW / case / "v18-configuration.json")
    if digest(bias) != config["stationary_bias"]["sha256"]:
        raise ValueError("V18 training data mismatch")
    phase = fit(tile, low_warming_weight(tile), SLOW_TRANSITION)
    low = inherited(job, LOWER, phase, bias, layout, months, blend, dates)
    high = inherited(job, UPPER, phase, bias, layout, months, blend, dates)
    offsets = {}
    if enabled:
        law = dict.fromkeys(VARS, "seasonal-location")
        shifts = fit_locations(tile, law, temperature_response(tile),
                               {LOWER: low, UPPER: high}, blend, dates)
        offsets = {key: shift * support_by_day for key, shift in shifts.items()}
    print(identifier, "temperature fitted", round(time.monotonic() - started, 2), flush=True)
    totals = {}
    def add(key, ds):
        sums = ds.fillna(0).astype(np.float64).sum("realization").transpose("time", "lat", "lon")
        totals[key] = sums if key not in totals else totals[key] + sums

    def daily(lowest, mean, highest):
        if not all(np.isfinite(a).all() for a in (lowest, mean, highest)):
            raise ArithmeticError("Non-finite temperature")
        data = {key: (DIMENSIONS, values) for key, values in zip(VARS, (lowest, mean, highest))}
        return xr.Dataset(data, coords=coords)

    for first in range(0, count, tile.batch):
        minimum, average = low(first)
        maximum, shared = high(first)
        np.testing.assert_array_equal(average, shared)
        if enabled:
            average = average + offsets["tas"]
            lo = np.minimum(minimum + offsets["tasmin"], average)
            hi = np.maximum(maximum + offsets["tasmax"], average)
            # Reduce the daily correction near the two thresholds that regressed on V18.
            lo_fraction = np.clip((np.abs(minimum - np.float32(293.15)) - .30) / 1.20, 0., 1.)
            hi_fraction = np.clip((np.abs(maximum - np.float32(273.15)) - .30) / 1.20, 0., 1.)
            lo_guard = np.minimum(minimum + offsets["tasmin"] * lo_fraction, average)
            hi_guard = np.maximum(maximum + offsets["tasmax"] * hi_fraction, average)
            protected = daily(lo_guard, average, hi_guard)
            changed = tuple(name for name in THERMAL if name != "GSL")
            add(GUARD, equivalent_annual_indices(protected, history, group_years=partition, columns=changed))
        else:
            lo, hi = minimum, maximum
        generated = daily(lo, average, hi)
        add(LABEL, equivalent_annual_indices(generated, history, group_years=partition, columns=THERMAL))
    del low, high
    print(identifier, "temperature evaluated", round(time.monotonic() - started, 2), flush=True)
    # Simulate the original calendar to retain the five-day window across 2015/16.
    # The initialization year itself is excluded from the experimental scores.
    rain = precipitation(job, layout, months, blend)
    print(identifier, "rain fitted", round(time.monotonic() - started, 2), flush=True)
    for first in range(0, count, tile.batch):
        values = rain(first)
        if not np.isfinite(values).all() or values.min() < 0:
            raise ArithmeticError("Non-physical daily precipitation")
        daily_rain = xr.Dataset({"pr": (DIMENSIONS, values)}, coords=all_coords)
        annual = equivalent_annual_indices(daily_rain, history, group_years=partition, columns=RAIN)
        add("rain", annual.isel(time=slice(1, None)))
    result = xr.merge((totals[LABEL], totals["rain"]), join="exact")
    model = (result / count).astype(np.float32)[list(CLIMX_INDEX_COLUMNS)]
    if not np.isfinite(model.to_array()).all():
        raise ArithmeticError("Invalid model output")
    if enabled:
        # Guard has the identical daily mean and precipitation. Retain their official scores.
        guards = xr.merge((totals[GUARD], totals[LABEL][["GSL"]], totals["rain"]), join="exact")
        model_guard = (guards / count).astype(np.float32)[list(CLIMX_INDEX_COLUMNS)]
        write_indices(model_guard, folder / f"{identifier}-guard.nc")
    write_indices(model, folder / f"{identifier}-location.nc")
    receipt = {"holdout": case, "members": count, "support": support, "corrected": enabled,
               "train": list(tile.training), "donors": dict(Counter(k for k,_ in plan.entries)),
               "latitude": tile.latitude_slots.tolist(), "longitude": tile.longitude_slots.tolist(),
               "elapsed": time.monotonic() - started, "script": digest(Path(__file__))}
    record(folder / f"{identifier}.json", receipt)
    return receipt


def records(case, offset):
    config = read(ARCHIVE / "run.json")["configuration"][case]
    rows = config["tile_rows"]
    baseline = control(case, rows)
    if FROZEN["selected"]["thermal"]["support_by_holdout"][case] >= CUTOFF:
        changes = tile_files(REVIEW / case, FINAL, rows)
        baseline = xr.merge((baseline[list(RAIN)], changes), join="exact")
    truth = tile_files(baseline_paths(case)[-1], "truth", rows)
    i, j = selection(offset)
    signals = [ds.isel(lat=i, lon=j)[list(CLIMX_INDEX_COLUMNS)] for ds in (truth, baseline)]
    slots = np.array(config["latitude_indices"])[i], np.array(config["longitude_indices"])[j]
    return *signals, *slots


def evaluate(case, folder, offset, counts, official):
    truth, v18, lat, lon = records(case, offset)
    forecast = {"stored48": v18.isel(time=slice(1, None))}
    mask = rnNSE._decode_mask()[0][lat[:, None], lon]
    for n in counts:
        key = f"{case}-{n}"
        source = read(folder / f"{key}.json")
        assert source["holdout"] == case and source["members"] == n
        assert source["latitude"] == lat.tolist() and source["longitude"] == lon.tolist()
        for strategy in CANDIDATES:
            if strategy == GUARD and not source["corrected"]:
                continue
            with xr.open_dataset(folder / f"{key}-{strategy}.nc") as ds:
                forecast[f"{strategy}{n}"] = ds.load()
    if "location48" in forecast:
        xr.testing.assert_equal(forecast["location48"], forecast["stored48"])
    item = {"land": int((mask >= 0).sum()), "regions": len(np.unique(mask[mask >= 0])), "periods": {}}
    for begin, end in ((2016,2100),(2016,2099),(2016,2057),(2058,2099)):
        period = f"{begin}-{end}"
        when = slice(f"{begin}-01-01", f"{end}-01-01")
        scores = {}
        for name, forecast_ds in forecast.items():
            actual, pred = truth.sel(time=when), forecast_ds.sel(time=when)
            score = sampled_score(actual, pred, lat, lon)
            if official and end in (2099,2100) and begin == 2016:
                check = official_score(actual, pred, lat, lon)
                np.testing.assert_allclose([score[k] for k in check], list(check.values()), atol=1e-8, rtol=0)
            score["temperature"] = float(np.mean([score[k] for k in THERMAL]))
            score["rain"] = float(np.mean([score[k] for k in RAIN]))
            scores[name] = score
        item["periods"][period] = scores
        print(case,period,{key: round(s["nNSE"],8) for key,s in scores.items()},flush=True)
    return item


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offset", type=int, nargs=3, default=[1,2,3])
    parser.add_argument("--members", type=int, nargs="+", default=[64,96])
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--partition", type=int, default=85)
    parser.add_argument("--name", default="pilot")
    parser.add_argument("--official", action="store_true")
    args=parser.parse_args()
    folder = HERE / args.name
    folder.mkdir(exist_ok=True)
    tasks=[]
    for case in TRAIN_SCENARIOS:
        for count in [*args.members, *([48] if args.replay and case=="ssp370" else [])]:
            note=folder / f"{case}-{count}.json"
            if note.is_file() and read(note)["script"] == digest(Path(__file__)):
                continue
            tasks.append((case, count, folder, args.offset, args.partition))
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures=[pool.submit(simulate,*task) for task in tasks]
        for done in as_completed(futures):
            receipt=done.result()
            print("ready",receipt["holdout"],receipt["members"],round(receipt["elapsed"],1),flush=True)
    results = {}
    for case in TRAIN_SCENARIOS:
        counts = [*args.members, *([48] if args.replay and case=="ssp370" else [])]
        results[case] = evaluate(case, folder, args.offset, counts, args.official)
    record(folder / "scores.json", {"selector":args.offset,"results":results,"wall":time.monotonic()-start,
                                   "official":args.official, "scenario_start":2016})


if __name__ == "__main__":
    main()
