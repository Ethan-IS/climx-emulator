"""Forced warming and native-resolution daily analog forecast models."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear
from scipy.special import logit
import xarray as xr

from native_inputs import DAYS_IN_MONTH, DONOR_YEARS, STAT_ROOT, THERMAL, WORK, monthly_statistics
from climx_analog import (
    FORCINGS, MULTIPLICATIVE_FLOORS, SEED, TEST_SCENARIO, VARIABLES,
    area_mean, forcing_features, official_file,
)

VARIANTS = ("future_mean", "future_spread", "matched_spread", "calibrated_spread")
YEARS = np.arange(2015, 2101)
FUTURE_DAYS = DAYS_IN_MONTH[None, :].repeat(len(YEARS), axis=0)
FUTURE_DAYS[-1, -1] -= 1
PROJECTION_WINDOW_DAYS = 730

@dataclass(frozen=True)
class ClimateState:
    projected: np.ndarray
    training: dict[str, np.ndarray]
    training_years: np.ndarray
    holdout_observed: np.ndarray | None
    corrections: dict[str, np.ndarray]

@dataclass(frozen=True)
class AnalogPlan:
    entries: tuple[tuple[str, int], ...]
    states: np.ndarray
    assignments: np.ndarray

@dataclass(frozen=True)
class ThermalMoments:
    position: np.ndarray
    trend: np.ndarray
    spread_trend: np.ndarray

@dataclass(frozen=True)
class RainMoments:
    mean_trend: np.ndarray
    wet_trend: np.ndarray
    wet_density: np.ndarray
    intensity_trend: np.ndarray
    wet_position: np.ndarray
    intensity_position: np.ndarray

@dataclass(frozen=True)
class CohortOffsets:
    temperature: dict[str, np.ndarray]
    wet_threshold: np.ndarray
    wet_intensity: np.ndarray

def read_forcing(lite: Path, scenario: str) -> xr.Dataset:
    suffix = f"test_forcings_{scenario}" if scenario == TEST_SCENARIO else f"train_{scenario}"
    with xr.open_dataset(official_file(lite, suffix)) as source:
        return source[list(FORCINGS)].isel(forcing_scenario=0, drop=True).load()

def observed_gmst(folder: Path) -> np.ndarray:
    manifest = json.loads((folder / "manifest.json").read_text())
    weights = np.cos(np.deg2rad(manifest["latitude"]))
    weights /= weights.sum() * len(manifest["longitude"])
    field = np.load(folder / "tas_monthly.npy", mmap_mode="r")
    global_monthly = np.einsum("tmij,i->tm", field[..., 0], weights)
    return np.sum(global_monthly * FUTURE_DAYS, axis=1) / FUTURE_DAYS.sum(axis=1)


def coarse_gmst(folder: Path, scenario: str) -> np.ndarray:
    with xr.open_dataset(official_file(folder, f"train_{scenario}")) as source:
        return area_mean(source.tas.isel(forcing_scenario=0)).groupby("time.year").mean().values


def learn_gmst(
    training: tuple[str, ...], target: str, native: Path = STAT_ROOT, lite: Path | None = None,
    training_years: np.ndarray | None = None,
    lite_forcing_training: tuple[str, ...] = (),
) -> ClimateState:
    lite = lite or WORK / "data/lite"
    history_file = official_file(lite, "hist_train_1932_2014")
    with xr.open_dataset(history_file) as source:
        historical_forcings = source[list(FORCINGS)].isel(forcing_scenario=0, drop=True).load()
    with np.load(native / "native-historical-gmst.npz") as contents:
        historical_obs = contents["temperature"]
        historical_years = contents["years"]
    historical_state = forcing_features(historical_forcings, None)
    historic_rows = np.searchsorted(historical_forcings.time_year.dt.year.values, historical_years)
    observed = {name: observed_gmst(native / name) for name in training}
    available = np.ones(len(YEARS), dtype=bool) if training_years is None else training_years
    lite_offset = 0.0
    if lite_forcing_training:
        if set(training).intersection(lite_forcing_training) or target in lite_forcing_training:
            raise ValueError("Additional forcing targets must be distinct permitted training scenarios")
        native_minus_lite = [observed[name][available] - coarse_gmst(lite, name)[available] for name in training]
        lite_offset = float(np.mean(native_minus_lite))
        observed.update({name: coarse_gmst(lite, name) + lite_offset for name in lite_forcing_training})
    forcing_training = tuple(observed)
    scenario_features = {
        name: forcing_features(historical_forcings, read_forcing(lite, name))
        for name in dict.fromkeys((*forcing_training, target))
    }
    predictors = np.vstack([historical_state[historic_rows], *(scenario_features[name][available] for name in forcing_training)])
    targets = np.concatenate([historical_obs, *(observed[name][available] for name in forcing_training)])
    mean, scale = predictors.mean(axis=0), predictors.std(axis=0)
    scaled = (predictors - mean) / scale
    center = targets.mean()
    penalty = np.eye(scaled.shape[1]) * np.sqrt(len(targets) * .002)
    fitted = lsq_linear(
        np.vstack((scaled, penalty)),
        np.concatenate((targets - center, np.zeros(scaled.shape[1]))), bounds=(0.0, np.inf),
    )
    if not fitted.success:
        raise ArithmeticError(fitted.message)
    inferred = {name: ((feature - mean) / scale) @ fitted.x + center for name, feature in scenario_features.items()}
    donor_residuals = {
        name: np.interp(YEARS, YEARS[available], observed[name][available] - inferred[name][available])
        for name in forcing_training
    }
    common_year_residual = np.mean(list(donor_residuals.values()), axis=0)
    smooth_correction = .65 * gaussian_filter1d(common_year_residual, 5, mode="nearest")
    expected = inferred[target] + smooth_correction
    donors = {
        name: gaussian_filter1d(inferred[name] + donor_residuals[name], 3, mode="nearest")
        for name in training
    }
    audit = {"raw": inferred[target], "shared_residual": smooth_correction,
             "global_coefficients": fitted.x, "global_feature_mean": mean,
             "global_feature_scale": scale, "global_intercept": np.array(center)}
    if lite_forcing_training:
        audit["lite_to_native_global_offset_kelvin"] = np.array(lite_offset)
    available_truth = target != TEST_SCENARIO and (native / target / "manifest.json").is_file()
    truth = observed_gmst(native / target) if available_truth else None
    return ClimateState(expected, donors, available, truth, audit)

def stratified_entries(state: ClimateState, training: tuple[str, ...], ensemble: int) -> tuple[tuple[str, int], ...]:
    minimum, maximum = np.quantile(state.projected, (.10, .90))
    entries = []
    slots, balance = divmod(ensemble, len(training))
    donor_years = DONOR_YEARS[state.training_years[DONOR_YEARS - YEARS[0]]]
    for ix, name in enumerate(training):
        count = slots + int(ix < balance)
        if count > len(donor_years):
            raise ValueError("The fixed ensemble requires at least one eligible donor per realization and scenario")
        values = state.training[name][donor_years - YEARS[0]]
        within = np.flatnonzero((values >= minimum - .25) & (values <= maximum + .25))
        if len(within) < count:
            distance = np.maximum(minimum - values, values - maximum)
            within = np.sort(np.argsort(distance, kind="stable")[:count])
        indices = [stratum[len(stratum) // 2] for stratum in np.array_split(within, count)]
        entries.extend((name, int(donor_years[position])) for position in indices)
    return tuple(entries)

def analog_plan(state: ClimateState, training: tuple[str, ...], ensemble: int, matched: bool) -> AnalogPlan:
    rng = np.random.default_rng(SEED)
    if matched:
        eligible = DONOR_YEARS[state.training_years[DONOR_YEARS - YEARS[0]]]
        bank = tuple((name, int(year)) for name in training for year in eligible)
    else:
        bank = stratified_entries(state, training, ensemble)
    values = np.array([state.training[name][year - YEARS[0]] for name, year in bank])
    if not matched:
        selection = np.stack([rng.permutation(ensemble) for _ in YEARS])
    else:
        chronology = np.array([year for _, year in bank])
        quantiles = (np.arange(ensemble) + .5) / ensemble
        selection = []
        for year, target_state in zip(YEARS, state.projected):
            loss = ((target_state - values) / .70) ** 2 + ((year - chronology) / 28.) ** 2
            weights = np.exp(-.5 * (loss - loss.min()))
            cdf = np.cumsum(weights) / np.sum(weights)
            selection.append(rng.permutation(np.searchsorted(cdf, quantiles)))
        selection = np.stack(selection)

    available = np.unique(selection)
    local = np.searchsorted(available, selection)
    return AnalogPlan(tuple(bank[i] for i in available), values[available], local)

def grid_selection(array: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    return array[..., lat[:, None], lon]

def monthly_tile(
    root: Path, names: tuple[str, ...], variable: str, lat: np.ndarray, lon: np.ndarray,
    available: np.ndarray,
) -> np.ndarray:
    result = []
    for name in names:
        field = np.load(root / name / f"{variable}_monthly.npy", mmap_mode="r")
        result.append(np.asarray(field[:, :, lat[:, None], lon, :])[available])
    return np.concatenate(result, axis=0)

def daily_bank(root: Path, plan: AnalogPlan, name: str, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    bank = []
    sources = {
        scenario: np.load(root / scenario / f"{name}_analog.npy", mmap_mode="r")
        for scenario in dict.fromkeys(scenario for scenario, _ in plan.entries)
    }
    for scenario, year in plan.entries:
        ix = np.searchsorted(DONOR_YEARS, year)
        bank.append(grid_selection(sources[scenario][ix], lat, lon))
    return np.stack(bank)

def seasonal_slope(values: np.ndarray, signal: np.ndarray) -> np.ndarray:
    variance = signal @ signal
    if variance < 1e-6:
        raise ValueError("Expected a measurable forced temperature change")
    rate = np.einsum("t,tmij->mij", signal, values, optimize=True) / variance
    smoothed = .8 * rate + .1 * (np.roll(rate, 1, axis=0) + np.roll(rate, -1, axis=0))
    return smoothed.astype(np.float32)

def estimate_tile_moments(
    root: Path, training: tuple[str, ...], state: ClimateState, lat: np.ndarray, lon: np.ndarray,
    ancillary_training: tuple[str, ...] | None = None,
) -> tuple[dict[str, ThermalMoments], RainMoments, dict[str, np.ndarray], float]:
    signal = np.concatenate([state.training[scenario][state.training_years] for scenario in training])
    center = float(signal.mean())
    signal -= center
    temperature, other = {}, {}
    for name in VARIABLES:
        case_samples = ancillary_training if ancillary_training is not None and name not in (*THERMAL, "pr") else training
        stats = monthly_tile(root, case_samples, name, lat, lon, state.training_years)
        if name in THERMAL:
            position = stats[..., 0].mean(axis=0)
            trend = seasonal_slope(stats[..., 0], signal).clip(-1.5, 6)
            spread = seasonal_slope(np.log(np.maximum(stats[..., 1], .2)), signal).clip(-.30, .30)
            temperature[name] = ThermalMoments(position, trend, spread)
        elif name == "pr":
            med = seasonal_slope(np.log(np.maximum(stats[..., 0], 0) + .08), signal).clip(-.60, .60)
            wet_position = logit(np.clip(stats[..., 2], .005, .995))
            wet = seasonal_slope(wet_position, signal).clip(-1.2, 1.2)
            mean_05 = np.clip(stats[..., 1].mean(axis=0), .005, .995)
            mean_2 = np.clip(stats[..., 3].mean(axis=0), .005, .995)
            slope = ((logit(mean_2) - logit(mean_05)) / np.log(4.)).clip(-6, -.35).astype(np.float32)
            intensity_position = np.log(np.maximum(stats[..., 4] - 1, .20))
            intensity = seasonal_slope(intensity_position, signal).clip(-.45, .45)
            rain = RainMoments(med, wet, slope, intensity, wet_position.mean(axis=0),
                               intensity_position.mean(axis=0))
        else:
            mean = stats[..., 0]
            if name in MULTIPLICATIVE_FLOORS:
                mean = np.log(np.maximum(mean, 0) + MULTIPLICATIVE_FLOORS[name])
            if case_samples == training:
                regressor = signal
            else:
                regressor = np.concatenate([state.training[case][state.training_years] for case in case_samples])
                regressor -= regressor.mean()
            other[name] = seasonal_slope(mean, regressor)
    return temperature, rain, other, center

def calibrate_cohort(
    analogs: dict[str, np.ndarray], plan: AnalogPlan,
    moments: tuple[dict[str, ThermalMoments], RainMoments, dict[str, np.ndarray], float],
) -> CohortOffsets:
    """Reduce sampling offsets in a fixed ensemble with training-only native climatology."""
    temperature, rain, _, center = moments
    mean_donor_anomaly = float(plan.states.mean() - center)
    boundaries = np.r_[0, np.cumsum(DAYS_IN_MONTH)]
    calendar = tuple(zip(boundaries[:-1], boundaries[1:]))
    offsets = {}
    for name, fitted in temperature.items():
        monthly = np.stack([analogs[name][:, start:stop].mean(axis=(0, 1)) for start, stop in calendar])
        expected = fitted.position + fitted.trend * mean_donor_anomaly
        offsets[name] = (.85 * (expected - monthly)).clip(-3., 3.).astype(np.float32)
    probabilities, intensities = [], []
    for start, stop in calendar:
        raw = analogs["pr"][:, start:stop]
        samples = raw.reshape(-1, *raw.shape[2:])
        _, _, wet, _, intensity = monthly_statistics(samples, "pr")
        probabilities.append(wet)
        intensities.append(intensity)
    wet_offset = rain.wet_position + rain.wet_trend * mean_donor_anomaly - logit(np.clip(probabilities, .005, .995))
    intensity_offset = (rain.intensity_position + rain.intensity_trend * mean_donor_anomaly
                        - np.log(np.maximum(np.asarray(intensities) - 1, .20)))
    return CohortOffsets(offsets, (.75 * wet_offset / rain.wet_density).clip(-.35, .35).astype(np.float32),
                         (.65 * intensity_offset).clip(-.35, .35).astype(np.float32))

def rainfall_update(
    weather: np.ndarray, rain: RainMoments, month: np.ndarray, delta: np.ndarray, spread: bool,
    offsets: CohortOffsets | None,
) -> np.ndarray:
    change = delta[:, :, None, None]
    if not spread:
        factor = .75 * rain.mean_trend[month][None, ...] * change
        np.exp(np.clip(factor, -.9, .9, out=factor), out=factor)
        return np.maximum(weather * factor, 0)
    threshold = .65 * (rain.wet_trend / rain.wet_density)[month][None, ...] * change
    intensity = .70 * rain.intensity_trend[month][None, ...] * change
    if offsets is not None:
        threshold += offsets.wet_threshold[month][None, ...]
        intensity += offsets.wet_intensity[month][None, ...]
    np.exp(np.clip(threshold, -.9, .9, out=threshold), out=threshold)
    np.exp(np.clip(intensity, -.9, .9, out=intensity), out=intensity)
    # The monotone daily mapping holds zero and uses the modeled one-millimeter crossing and wet intensity.
    mm = np.maximum(weather * 86400.0, 0)
    updated = np.where(mm <= threshold, mm / threshold, 1 + (mm - threshold) * intensity)
    return (updated / 86400.0).astype(np.float32)

def project_field(
    name: str, bank: np.ndarray, selected: np.ndarray, days: np.ndarray, months: np.ndarray,
    donor_state: np.ndarray, target_state: np.ndarray,
    moments: tuple[dict[str, ThermalMoments], RainMoments, dict[str, np.ndarray], float], spread: bool,
    offsets: CohortOffsets | None = None,
) -> np.ndarray:
    weather = np.empty((len(selected), len(days), *bank.shape[-2:]), dtype=np.float32)
    for first in range(0, len(days), PROJECTION_WINDOW_DAYS):
        window = slice(first, first + PROJECTION_WINDOW_DAYS)
        weather[:, window] = project_window(
            name, bank, selected[:, window], days[window], months[window], donor_state[:, window],
            target_state[window], moments, spread, offsets,
        )
    return weather


def project_window(
    name: str, bank: np.ndarray, selected: np.ndarray, days: np.ndarray, months: np.ndarray,
    donor_state: np.ndarray, target_state: np.ndarray,
    moments: tuple[dict[str, ThermalMoments], RainMoments, dict[str, np.ndarray], float], spread: bool,
    offsets: CohortOffsets | None,
) -> np.ndarray:
    thermal, rain, other, climate_center = moments
    delta = (target_state[None, :] - donor_state).astype(np.float32)
    analog = bank[selected, days[None, :]].astype(np.float32, copy=False)
    if name == "pr":
        return rainfall_update(analog, rain, months, delta, spread, offsets)
    if name in THERMAL:
        stats = thermal[name]
        trend = stats.trend[months][None, ...]
        if spread:
            reference = stats.position[months][None, ...] + trend * (donor_state[:, :, None, None] - climate_center)
            displacement = analog - reference.astype(np.float32)
            spread_factor = .65 * stats.spread_trend[months][None, ...] * delta[:, :, None, None]
            np.exp(np.clip(spread_factor, -.35, .35, out=spread_factor), out=spread_factor)
            analog += displacement * (spread_factor - 1)
        if offsets is not None:
            analog += offsets.temperature[name][months][None, ...]
        return analog + trend * delta[:, :, None, None]
    shift = other[name][months][None, ...] * delta[:, :, None, None]
    if name in MULTIPLICATIVE_FLOORS:
        np.exp(np.clip(shift, -.8, .8, out=shift), out=shift)
        analog *= shift
        np.maximum(analog, 0, out=analog)
        return analog
    return analog + shift
