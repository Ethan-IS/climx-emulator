"""Fit ClimX daily-field analog emulators and score held-out emissions scenarios."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import inspect
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
import xarray as xr

WORK = Path(__file__).resolve().parents[1]
UPSTREAM = WORK / "upstream"
sys.path.insert(0, str(UPSTREAM))
import rnNSE
from src import indices_xclim
from src.utils.indices_utils import format_indices
from src.utils.kaggle_submission import CLIMX_INDEX_COLUMNS, write_kaggle_submission_parquet
from src.utils.original_data_values import LAT, LON

VARIABLES = ("tas", "tasmin", "tasmax", "pr", "huss", "psl", "sfcWind")
FORCINGS = ("CO2_LBC", "CH4_LBC", "N2O_LBC")
TRAIN_SCENARIOS = ("ssp126", "ssp370", "ssp585")
TEST_SCENARIO = "ssp245"
MULTIPLICATIVE_FLOORS = {"pr": 0.08 / 86400, "huss": 1e-6, "sfcWind": 0.08}
RELEASE = "262ab0501be8808e909e768e489926356f6639e8"
SEED = 74721

@dataclass(frozen=True)
class ClimateData:
    inputs: dict[str, xr.Dataset]
    daily: dict[str, xr.Dataset]
    history: xr.Dataset
    history_forcings: xr.Dataset
    history_temperature: xr.DataArray

@dataclass(frozen=True)
class AnalogModel:
    slopes: np.ndarray
    warming: dict[str, np.ndarray]
    donor_years: tuple[tuple[str, int], ...]
    precipitation_scale: float

def official_file(folder: Path, suffix: str) -> Path:
    matches = sorted(folder.glob(f"*{suffix}.nc"))
    if len(matches) != 1:
        raise ValueError(f"Expected one {suffix} NetCDF in {folder}, got {len(matches)}")
    return matches[0]

def load_local(folder: Path) -> ClimateData:
    inputs, daily = {}, {}
    for scenario in (*TRAIN_SCENARIOS, TEST_SCENARIO):
        suffix = f"train_{scenario}" if scenario in TRAIN_SCENARIOS else f"test_forcings_{scenario}"
        with xr.open_dataset(official_file(folder, suffix)) as ds:
            ds = ds.isel(forcing_scenario=0, drop=True)
            inputs[scenario] = ds[list(FORCINGS)].load().assign_coords(time=("time", ds.time.values))
            if scenario in TRAIN_SCENARIOS:
                daily[scenario] = ds[list(VARIABLES)].load()

    with xr.open_dataset(official_file(folder, "hist_train_1932_2014")) as ds:
        ds = ds.isel(forcing_scenario=0, drop=True)
        history_forcings = ds[list(FORCINGS)].load()
        history_temperature = area_mean(ds.tas).groupby("time.year").mean().load()
        history = ds[["tasmin", "tasmax", "pr"]].sel(time=slice("1961", "1990")).load()
    return ClimateData(inputs, daily, history, history_forcings, history_temperature)

def area_mean(temperature: xr.DataArray) -> xr.DataArray:
    weights = np.cos(np.deg2rad(temperature.lat))
    return temperature.weighted(weights).mean(("lat", "lon"))

def causal_smooth(values: np.ndarray, half_life: float) -> np.ndarray:
    weight = -np.expm1(-np.log(2) / half_life)
    result = values.copy()
    for year in range(1, len(values)):
        result[year] = result[year - 1] + weight * (values[year] - result[year - 1])
    return result

def forcing_features(history: xr.Dataset, scenario: xr.Dataset | None) -> np.ndarray:
    past = history[list(FORCINGS)].to_array().transpose("time_year", "variable").values
    future = None if scenario is None else scenario[list(FORCINGS)].to_array().transpose("time_year", "variable").values
    raw = past if future is None else np.concatenate((past, future))
    if not np.isfinite(raw).all() or np.any(raw <= 0):
        raise ValueError("Expected positive well-mixed greenhouse gas concentrations")
    log_relative = np.log(raw / past[0, :]).astype(np.float64)
    features = np.column_stack((
        causal_smooth(log_relative[:, 0], 3),
        causal_smooth(log_relative[:, 0], 24),
        causal_smooth(log_relative[:, 1], 8),
        causal_smooth(log_relative[:, 2], 12),
    ))
    return features if scenario is None else features[len(past):]

def fit_warming(data: ClimateData, training: tuple[str, ...]) -> dict[str, np.ndarray]:
    all_features = {
        name: forcing_features(data.history_forcings, inputs)
        for name, inputs in data.inputs.items()
    }
    historical_features = forcing_features(data.history_forcings, None)
    retained = np.searchsorted(data.history_forcings.time_year.dt.year.values, data.history_temperature.year)
    features = np.vstack([historical_features[retained], *(all_features[name] for name in training)])
    targets = np.concatenate([
        data.history_temperature.values,
        *(area_mean(data.daily[name].tas).groupby("time.year").mean().values for name in training),
    ])
    mean, std = features.mean(axis=0), features.std(axis=0)
    scaled = (features - mean) / std
    target_center = targets.mean()
    penalty = np.eye(scaled.shape[1]) * np.sqrt(len(targets) * 0.002)
    result = lsq_linear(
        np.vstack((scaled, penalty)),
        np.concatenate((targets - target_center, np.zeros(scaled.shape[1]))),
        bounds=(0.0, np.inf),
    )
    if not result.success:
        raise RuntimeError(result.message)
    all_features["historical"] = historical_features
    return {
        name: ((values - mean) / std) @ result.x + target_center
        for name, values in all_features.items()
    }

def monthly_observations(field: xr.DataArray) -> np.ndarray:
    monthly = field.transpose("time", "lat", "lon").resample(time="MS").mean().values
    if len(monthly) != 86 * 12:
        raise ValueError("Expected a month for every year between 2015 and 2100")
    return monthly.reshape(86, 12, *monthly.shape[1:])

def local_trends(data: ClimateData, training: tuple[str, ...], warming: dict[str, np.ndarray]) -> np.ndarray:
    global_signal = np.concatenate([warming[scenario] for scenario in training])
    centered = global_signal - global_signal.mean()
    variance = centered @ centered
    slopes = []
    for variable in VARIABLES:
        values = np.concatenate([monthly_observations(data.daily[scenario][variable]) for scenario in training])
        if variable in MULTIPLICATIVE_FLOORS:
            values = np.log(np.maximum(values, 0) + MULTIPLICATIVE_FLOORS[variable])
        response = np.einsum("t,tmij->mij", centered, values, optimize=True) / variance
        seasonal = 0.70 * response + 0.15 * (np.roll(response, 1, axis=0) + np.roll(response, -1, axis=0))
        if variable in {"tas", "tasmin", "tasmax"}:
            seasonal = np.clip(seasonal, -1.5, 5.0)
        elif variable in MULTIPLICATIVE_FLOORS:
            seasonal = np.clip(seasonal, -0.45, 0.45)
        slopes.append(seasonal.astype(np.float32))
    return np.stack(slopes, axis=-1)

def build_donors(training: tuple[str, ...], ensemble: int, seed: int) -> tuple[tuple[str, int], ...]:
    rng = np.random.default_rng(seed)
    count, remainder = divmod(ensemble, len(training))
    donors = []
    for location, scenario in enumerate(training):
        chunks = np.array_split(np.arange(2016, 2100), count + int(location < remainder))
        donors.extend((scenario, int(rng.choice(years))) for years in chunks)
    return tuple(donors)

def fit(data: ClimateData, training: tuple[str, ...], ensemble: int, precipitation_scale: float, seed: int) -> AnalogModel:
    warming = fit_warming(data, training)
    slopes = local_trends(data, training, warming)
    return AnalogModel(slopes, warming, build_donors(training, ensemble, seed), precipitation_scale)

def calendar_layout(time_coordinate: xr.DataArray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    year = time_coordinate.dt.year.values
    return year - year.min(), time_coordinate.dt.dayofyear.values - 1, time_coordinate.dt.month.values - 1

def donor_bank(data: ClimateData, donors: tuple[tuple[str, int], ...]) -> np.ndarray:
    arrays = []
    for scenario, year in donors:
        daily = data.daily[scenario].sel(time=str(year))
        if daily.sizes["time"] != 365:
            raise ValueError(f"Donor year {scenario}/{year} is incomplete")
        arrays.append(daily[list(VARIABLES)].to_array("variable").transpose("time", "lat", "lon", "variable").values)
    return np.stack(arrays)

def predict_daily(
    model: AnalogModel, bank: np.ndarray, target: str, time_coordinate: xr.DataArray,
    latitude: xr.DataArray, longitude: xr.DataArray, assignments: np.ndarray,
) -> xr.Dataset:
    year, day, month = calendar_layout(time_coordinate)
    assignment = assignments[year]
    source_state = np.array([model.warming[name][year_id - 2015] for name, year_id in model.donor_years])
    change = (model.warming[target][year] - source_state[assignment]).astype(np.float32)
    projected = bank[assignment, day].astype(np.float32, copy=True)
    for position, name in enumerate(VARIABLES):
        response = model.slopes[month, :, :, position] * change[:, None, None]
        if name in MULTIPLICATIVE_FLOORS:
            if name == "pr":
                response *= model.precipitation_scale
            projected[..., position] *= np.exp(np.clip(response, -1, 1))
        else:
            projected[..., position] += response

    tas, minimum, maximum = (VARIABLES.index(name) for name in ("tas", "tasmin", "tasmax"))
    projected[..., minimum] = np.minimum(projected[..., minimum], projected[..., tas])
    projected[..., maximum] = np.maximum(projected[..., maximum], projected[..., tas])
    result = xr.Dataset(
        {name: (("time", "lat", "lon"), projected[..., i]) for i, name in enumerate(VARIABLES)},
        coords={"time": time_coordinate.values, "lat": latitude.values, "lon": longitude.values},
    )
    return result

def annual_indices(
    daily: xr.Dataset, history: xr.Dataset, columns: tuple[str, ...] = CLIMX_INDEX_COLUMNS,
) -> xr.Dataset:
    results = {}
    for name in columns:
        function = indices_xclim.SELECTED_INDICES[name]
        arguments = {"historical_data_path": history} if "historical_data_path" in inspect.signature(function).parameters else {}
        results[name] = function(daily, **arguments)
    formatted = format_indices(results, "analog", "local", save_indices=False)
    return xr.Dataset(formatted)[list(columns)].load()

def predict_indices(
    data: ClimateData, model: AnalogModel, target: str, seed: int,
    columns: tuple[str, ...] = CLIMX_INDEX_COLUMNS,
) -> xr.Dataset:
    rng = np.random.default_rng(seed)
    calendar = data.inputs[target].time
    reference = data.daily[model.donor_years[0][0]]
    bank = donor_bank(data, model.donor_years)
    ensemble = len(model.donor_years)
    assignments = np.stack([rng.permutation(ensemble) for _ in range(86)])
    total = None
    for member in range(ensemble):
        started = time.perf_counter()
        daily = predict_daily(model, bank, target, calendar, reference.lat, reference.lon, assignments[:, member])
        indices = annual_indices(daily, data.history, columns)
        if bool(indices.to_array().isnull().any()):
            logging.warning("Official indices contain undefined cells; using writer convention (0).")
            indices = indices.fillna(0)
        indices = indices.astype(np.float64)
        total = indices if total is None else total + indices
        logging.info("%s member %02d/%02d in %.2fs", target, member + 1, ensemble, time.perf_counter() - started)
    return total / ensemble

def upscale(indices: xr.Dataset) -> xr.Dataset:
    return indices.sortby("lat").sortby("lon").interp(
        lat=np.asarray(LAT, dtype=float), lon=np.asarray(LON, dtype=float),
        method="nearest", kwargs={"fill_value": "extrapolate"},
    )

def score_indices(
    truth: xr.Dataset, prediction: xr.Dataset, columns: tuple[str, ...] = CLIMX_INDEX_COLUMNS,
) -> dict[str, float]:
    both_coarse = truth.sizes["lat"] != len(LAT) and prediction.sizes["lat"] != len(LAT)
    if both_coarse:
        np.testing.assert_allclose(truth.lat.values, prediction.lat.values, rtol=0, atol=1e-5)
        np.testing.assert_allclose(truth.lon.values, prediction.lon.values, rtol=0, atol=1e-5)
        prediction = prediction.assign_coords(lat=truth.lat.values, lon=truth.lon.values)
        lat_positions = abs(truth.lat.values[:, None] - np.asarray(LAT)).argmin(axis=0)
        lon_positions = abs(truth.lon.values[:, None] - np.asarray(LON)).argmin(axis=0)
    else:
        truth = truth if truth.sizes["lat"] == len(LAT) else upscale(truth)
        prediction = prediction if prediction.sizes["lat"] == len(LAT) else upscale(prediction)

    truth, prediction = xr.align(truth, prediction, join="exact")
    scores = {}
    for name in columns:
        actual = truth[name].transpose("time", "lat", "lon").fillna(0).values
        model = prediction[name].transpose("time", "lat", "lon").fillna(0).values
        if both_coarse:
            actual = actual[:, lat_positions[:, None], lon_positions]
            model = model[:, lat_positions[:, None], lon_positions]
        scores[name] = rnNSE.score(pd.DataFrame({name: actual.ravel()}), pd.DataFrame({name: model.ravel()}), "row_id")
    scores["nNSE"] = float(np.mean(list(scores.values())))
    return scores

def skill_summary(scores: dict[str, float]) -> dict[str, float]:
    rain = ("Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII")
    return {"nNSE": scores["nNSE"], "precipitation": float(np.mean([scores[name] for name in rain])),
            "temperature": float(np.mean([scores[name] for name in CLIMX_INDEX_COLUMNS if name not in rain]))}

def write_json(path: Path, values: dict) -> None:
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")

def physical_climatology(folder: Path, calendar: xr.DataArray) -> xr.Dataset:
    source = official_file(folder, "hist_train_1932_2014")
    with xr.open_dataset(source) as dataset:
        reference = dataset[list(VARIABLES)].isel(forcing_scenario=0, drop=True)
        recent = reference.sel(time=slice("1985-01-01", "2014-12-31")).load()
        seasonal = recent.groupby("time.dayofyear").mean("time")
    daily = seasonal.sel(dayofyear=calendar.dt.dayofyear)
    return daily.drop_vars("dayofyear")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["validate", "submit"])
    parser.add_argument("--lite", type=Path, default=WORK / "data/lite")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout", nargs="+", choices=TRAIN_SCENARIOS, default=["ssp370", "ssp126"])
    parser.add_argument("--ensemble", type=int, default=12)
    parser.add_argument("--precipitation-scale", type=float, default=0.65)
    args = parser.parse_args()
    if args.ensemble < len(TRAIN_SCENARIOS):
        parser.error("Use at least three realizations")
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    data = load_local(args.lite)
    logging.info("Loaded training fields and public test inputs in %.2fs", time.perf_counter() - started)

    if args.mode == "validate":
        baseline = annual_indices(physical_climatology(args.lite, data.inputs[args.holdout[0]].time), data.history)
        records = {}
        for target in args.holdout:
            fold_start = time.perf_counter()
            training = tuple(name for name in TRAIN_SCENARIOS if name != target)
            expected = annual_indices(data.daily[target], data.history)
            model = fit(data, training, args.ensemble, args.precipitation_scale, SEED)
            candidate = predict_indices(data, model, target, SEED)
            expected.to_netcdf(args.out / f"{target}_lite_truth_indices.nc")
            candidate.to_netcdf(args.out / f"{target}_lite_analog_indices.nc")
            observed = area_mean(data.daily[target].tas).groupby("time.year").mean().values
            records[target] = {
                "train_scenarios": list(training),
                "climatology": score_indices(expected, baseline),
                "analog": score_indices(expected, candidate),
                "global_temperature_rmse_K": float(np.sqrt(np.mean((observed - model.warming[target]) ** 2))),
                "seconds": time.perf_counter() - fold_start,
            }
            write_json(args.out / "lite_validation.json", records)
            logging.info("%s climatology %s, analog %s", target, skill_summary(records[target]["climatology"]),
                         skill_summary(records[target]["analog"]))
    else:
        model = fit(data, TRAIN_SCENARIOS, args.ensemble, args.precipitation_scale, SEED)
        indices = predict_indices(data, model, TEST_SCENARIO, SEED)
        result = upscale(indices)
        if dict(result.sizes) != dict(time=86, lat=192, lon=288):
            raise RuntimeError(f"Unexpected submission shape {dict(result.sizes)}")
        path = write_kaggle_submission_parquet(result, args.out / "submission_climx_analog_lite.parquet")
        np.savez_compressed(args.out / "analog_lite_parameters.npz", slopes=model.slopes,
                            donor_scenarios=np.array([name for name, _ in model.donor_years]),
                            donor_years=np.array([year for _, year in model.donor_years]),
                            test_global_temperature=model.warming[TEST_SCENARIO])
        indices.to_netcdf(args.out / "lite_analog_indices.nc")
        write_json(args.out / "lite_final_run.json", {
            "dataset_revision": RELEASE, "training_scenarios": list(TRAIN_SCENARIOS), "test_scenario": TEST_SCENARIO,
            "seed": SEED, "ensemble": args.ensemble, "precipitation_scale": args.precipitation_scale,
            "seconds": time.perf_counter() - started, "file_size": path.stat().st_size,
        })
    logging.info("Complete in %.2fs", time.perf_counter() - started)

if __name__ == "__main__":
    main()
