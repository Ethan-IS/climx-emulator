"""Test training-only wet-day amount calibration before the ClimX indices."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import xarray as xr

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "improvement-v2"))
from native_inputs import WORK as DATA_WORK
from climx_analog import TRAIN_SCENARIOS, annual_indices, calendar_layout, official_file, score_indices, write_json
from future_model import analog_plan, daily_bank, estimate_tile_moments, learn_gmst, project_field
from future_runner import DIMENSIONS, projected_calendar

RAIN = ("Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII")
MILLIMETERS = 86400.0
MEMBERS = 12
YEARS_PER_GROUP = 10


def wet_quantiles(rain: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Take percentiles of the amount above a wet-day threshold in mm."""
    count = np.count_nonzero(rain >= 1., axis=0)
    amounts = np.sort(np.where(rain >= 1., rain - 1., np.inf), axis=0)
    quantile = [
        np.take_along_axis(amounts, (np.maximum(count-1, 0) * p).astype(np.intp)[None, ...], axis=0)[0]
        for p in (.5, .9)
    ]
    return tuple(np.where(count >= 12, q, 0.) for q in quantile) + (count >= 12,)


def chosen_weather(training: tuple[str,...], observations: dict, climate: dict, target: float) -> np.ndarray:
    groups = []
    for name in training:
        distances = np.abs(climate[name] - target)
        positions = np.argsort(distances, kind="stable")[:6]
        groups.append(observations[name][positions])
    return np.concatenate(groups, axis=0)


def fit_tail(
    rain: np.ndarray, observed: dict[str,np.ndarray], training: tuple[str,...],
    state, years: np.ndarray, month_numbers: np.ndarray,
) -> np.ndarray:
    result = rain.copy()
    for start in range(0, 86, YEARS_PER_GROUP):
        stop = min(start + YEARS_PER_GROUP, 86)
        climate = float(np.mean(state.projected[start:stop]))
        reference = chosen_weather(training, observed, state.training, climate)
        for month in range(12):
            where = (years >= start) & (years < stop) & (month_numbers == month)
            member_days = result[:,where] * MILLIMETERS
            shape = member_days.shape[-2:]
            current = member_days.reshape(-1, *shape)
            sample = reference[:, month_numbers[:365] == month].reshape(-1, *shape)
            med_from, high_from, enough_source = wet_quantiles(current)
            med_to, high_to, enough_destination = wet_quantiles(sample)
            enough = enough_source & enough_destination
            low = np.clip(np.sqrt((med_to + .15) / (med_from + .15)), .8, 1.25)
            high = np.clip(np.sqrt((high_to - med_to + .15) / (high_from - med_from + .15)), .8, 1.25)
            excess = current - 1.
            calibrated = 1. + np.minimum(excess, med_from) * low + np.maximum(excess - med_from, 0.) * high
            valid = (current > 1.) & enough
            altered = np.where(valid, calibrated/MILLIMETERS,
                               result[:,where].reshape(current.shape))
            result[:,where] = altered.reshape(member_days.shape)
    return result


def run_fold(target: str) -> tuple[str,dict]:
    started = time.perf_counter()
    lite = DATA_WORK / "data/lite"
    stats = WORK / "improvement-v2/lite-probe"
    training = tuple(name for name in TRAIN_SCENARIOS if name != target)
    state = learn_gmst(training, target, native=stats, lite=lite)
    plan = analog_plan(state, training, MEMBERS, matched=False)
    calendar = projected_calendar()
    years, days, months = calendar_layout(calendar)
    with xr.open_dataset(official_file(lite, "hist_train_1932_2014")) as data:
        history = data[["pr"]].isel(forcing_scenario=0, drop=True).sel(time=slice("1961","1990")).load()
    lat, lon = np.arange(len(history.lat)), np.arange(len(history.lon))
    moments = estimate_tile_moments(stats, training, state, lat, lon)
    selection = plan.assignments[years].T
    bank = daily_bank(stats, plan, "pr", lat, lon)
    base = project_field("pr", bank, selection, days, months, plan.states[selection], state.projected[years],
                         moments, True)
    observed = {}
    for name in training:
        with xr.open_dataset(official_file(lite, f"train_{name}")) as data:
            rain = data.pr.isel(forcing_scenario=0).values * MILLIMETERS
        padded = np.concatenate((rain, np.full_like(rain[:1], np.nan)), axis=0)
        observed[name] = padded.reshape(86,365,len(lat),len(lon))
    changed = fit_tail(base, observed, training, state, years, months)
    np.testing.assert_array_equal(base * MILLIMETERS >= 1, changed * MILLIMETERS >= 1)
    if not np.isfinite(changed).all() or changed.min() < 0:
        raise ArithmeticError("Calibrated rain must remain finite and nonnegative")
    with xr.open_dataset(WORK / "improvement/lite-validation-16" / f"{target}_lite_truth_indices.nc") as data:
        truth = data[list(RAIN)].fillna(0).load()
    scores = {}
    for mode, rain in (("v2",base), ("wet_amount_calibration",changed)):
        daily = xr.Dataset({"pr":(DIMENSIONS, rain)}, coords={"time": calendar.values, "lat":history.lat,"lon":history.lon})
        indices = annual_indices(daily, history, RAIN).fillna(0).mean("realization",dtype=np.float64).astype(np.float32)
        scores[mode] = score_indices(truth, indices, RAIN)
    np.testing.assert_allclose([scores["v2"][n] for n in ("CDD","CWD")],
                               [scores["wet_amount_calibration"][n] for n in ("CDD","CWD")],rtol=0,atol=1e-10)
    print(target, 'baseline',round(scores["v2"]["nNSE"],6),'calibrated',
          round(scores["wet_amount_calibration"]["nNSE"],6),f'{time.perf_counter()-started:.1f}s',flush=True)
    return target, {"scores":scores, "train":list(training), "seconds":time.perf_counter()-started}


def main() -> None:
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        folds=dict(f.result() for f in as_completed(pool.submit(run_fold,name) for name in TRAIN_SCENARIOS))
    write_json(Path(sys.argv[1]), {"folds":folds, "metric":"mean nNSE of the six precipitation indices",
               "calibration":"positive wet-day amounts matched by month to six years per training scenario nearest in global warming",
               "ensemble":MEMBERS})


if __name__ == "__main__":
    main()
