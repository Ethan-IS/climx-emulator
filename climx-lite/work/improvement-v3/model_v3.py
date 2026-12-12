"""Native daily ensemble sampling and training-only weather calibration."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.special import logit

from prepare_v3 import DONOR_YEARS, YEARS, WORK
from native_inputs import THERMAL
from climx_analog import SEED, VARIABLES
from future_model import (
    AnalogPlan, ClimateState, RainMoments, ThermalMoments, analog_plan, estimate_tile_moments,
    grid_selection, monthly_tile, project_field, seasonal_slope,
)


@dataclass(frozen=True)
class Strategy:
    name: str
    sampling: str
    members: int
    thermal: str = "base"
    rain: str = "base"


STRATEGIES = {
    item.name: item for item in (
        Strategy("legacy12", "legacy", 12),
        Strategy("legacy24", "legacy", 24),
        Strategy("balanced24", "balanced", 24),
        Strategy("pooled24", "pooled", 24),
        Strategy("pooled36", "pooled", 36),
        Strategy("pooled48", "pooled", 48),
        Strategy("decadal24", "decadal", 24),
        Strategy("cohort24", "pooled", 24, thermal="cohort"),
        Strategy("coherent24", "pooled", 24, thermal="coherent"),
        Strategy("anchors24", "pooled", 24, rain="anchors"),
        Strategy("joint24", "pooled", 24, thermal="cohort", rain="anchors"),
        Strategy("cohort36", "pooled", 36, thermal="cohort"),
        Strategy("joint36", "pooled", 36, thermal="cohort", rain="anchors"),
        Strategy("cohort48", "pooled", 48, thermal="cohort"),
        Strategy("joint48", "pooled", 48, thermal="cohort", rain="anchors"),
        Strategy("curve48", "pooled", 48, thermal="curvature"),
        Strategy("cohort64", "pooled", 64, thermal="cohort"),
        Strategy("gated64", "pooled", 64, thermal="cohort", rain="gated"),
        Strategy("cohort80", "pooled", 80, thermal="cohort"),
        Strategy("cohort96", "pooled", 96, thermal="cohort"),
    )
}


@dataclass(frozen=True)
class RainAnchor:
    position: np.ndarray
    trend: np.ndarray
    density: np.ndarray
    support: np.ndarray
    ensemble_offset: np.ndarray


@dataclass(frozen=True)
class Calibration:
    thermal: dict[str, np.ndarray]
    rain: tuple[RainAnchor, RainAnchor] | None
    rain_weight: np.ndarray | None


@dataclass(frozen=True)
class DailyTileModel:
    moments: tuple[dict[str, ThermalMoments], RainMoments, dict[str, np.ndarray], float]
    weather: dict[str, np.ndarray]
    corrections: Calibration
    ancillary_states: np.ndarray | None


def minimum_distance(
    states: np.ndarray, dates: np.ndarray, target_states: np.ndarray, target_dates: np.ndarray,
    timing_weight: float,
) -> np.ndarray:
    warming_cost = ((target_states[:, None] - states[None, :]) / .48) ** 2
    date_cost = timing_weight * ((target_dates[:, None] - dates[None, :]) / 32.) ** 2
    _, donors = linear_sum_assignment(warming_cost + date_cost)
    if len(donors) != len(target_states):
        raise ValueError(f"Requested {len(target_states)} distinct analogs but only {len(states)} are staged")
    return donors


def choose_fixed(state: ClimateState, climate: np.ndarray, dates: np.ndarray, available: np.ndarray, n: int) -> np.ndarray:
    if n == 0:
        return np.array([], dtype=np.int64)
    positions = np.rint(np.linspace(4, len(YEARS) - 5, n)).astype(int)
    selected = minimum_distance(climate[available], dates[available], state.projected[positions], YEARS[positions], .16)
    return available[selected]


def plan_members(state: ClimateState, training: tuple[str, ...], strategy: Strategy) -> AnalogPlan:
    if strategy.sampling == "legacy":
        return analog_plan(state, training, strategy.members, matched=False)
    rng = np.random.default_rng(SEED)
    bank = tuple((name, int(year)) for name in training for year in DONOR_YEARS
                 if state.training_years[year - YEARS[0]])
    dates = np.array([year for _, year in bank])
    states = np.array([state.training[name][year - YEARS[0]] for name, year in bank])
    choices = np.arange(len(bank))
    if strategy.sampling == "balanced":
        labels = np.array([name for name, _ in bank])
        nset, remainder = divmod(strategy.members, len(training))
        fixed = np.concatenate([
            choose_fixed(state, states, dates, choices[labels == name], nset + (i < remainder))
            for i, name in enumerate(training)
        ])
        assignment = np.stack([rng.permutation(fixed) for _ in YEARS])
    elif strategy.sampling == "decadal":
        fixed = choose_fixed(state, states, dates, choices, strategy.members // 2)
        available = np.setdiff1d(choices, fixed)
        assignment = []
        for start in range(0, len(YEARS), 10):
            stop = min(start + 10, len(YEARS))
            midpoint = (start + stop - 1) // 2
            # The fixed half retains weather diversity and the other half follows decadal climate.
            count = strategy.members - len(fixed)
            expected = np.linspace(state.projected[midpoint] - .30, state.projected[midpoint] + .30, count)
            matched = minimum_distance(states[available], dates[available], expected,
                                       np.full(count, YEARS[midpoint]), .25)
            chosen = np.r_[fixed, available[matched]]
            assignment.extend(rng.permutation(chosen) for _ in range(start, stop))
        assignment = np.stack(assignment)
    else:
        fixed = choose_fixed(state, states, dates, choices, strategy.members)
        assignment = np.stack([rng.permutation(fixed) for _ in YEARS])
    active = np.unique(assignment)
    return AnalogPlan(tuple(bank[index] for index in active), states[active], np.searchsorted(active, assignment))


def daily_arrays(root: Path, plan: AnalogPlan, name: str, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    sources = {}
    for scenario in dict.fromkeys(name for name, _ in plan.entries):
        optional = root / scenario / f"{name}_analog-by-latitude.npy"
        tiled = optional.is_file()
        path = optional if tiled else root / scenario / f"{name}_analog.npy"
        sources[scenario] = np.load(path, mmap_mode="r"), tiled
    weather = []
    for scenario, year in plan.entries:
        values, tiled = sources[scenario]
        donor = np.searchsorted(DONOR_YEARS, year)
        if tiled:
            selected = np.take(values[lat, donor], lon, axis=2).transpose(1,0,2)
        else:
            selected = grid_selection(values[donor], lat, lon)
        weather.append(selected)
    return np.stack(weather)


def ancillary_sources(root: Path, training: tuple[str, ...]) -> tuple[str, ...]:
    fields = tuple(name for name in VARIABLES if name not in (*THERMAL, "pr"))
    ready = tuple(case for case in training if all((root / case / f"{name}_analog.npy").is_file() for name in fields))
    if not ready:
        raise ValueError("At least one trained scenario must supply the auxiliary daily variables")
    return ready


def ancillary_plan(plan: AnalogPlan, state: ClimateState, training: tuple[str, ...]) -> AnalogPlan:
    usable_years = DONOR_YEARS[state.training_years[DONOR_YEARS - YEARS[0]]]
    choices = tuple((name,int(year)) for name in training for year in usable_years)
    temperatures = np.array([state.training[name][year-YEARS[0]] for name,year in choices])
    dates = np.array([year for _,year in choices])
    assignments = []
    for i, (scenario,year) in enumerate(plan.entries):
        if scenario in training:
            assignments.append(choices.index((scenario,year)))
        else:
            cost = ((temperatures-plan.states[i])/.55)**2 + .18*((dates-year)/26.)**2
            assignments.append(int(cost.argmin()))
    return AnalogPlan(tuple(choices[ix] for ix in assignments),temperatures[assignments],plan.assignments)


def donor_months(root: Path, plan: AnalogPlan, name: str, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    sources = {scenario: np.load(root / scenario / f"{name}_monthly.npy", mmap_mode="r")
               for scenario in dict.fromkeys(name for name, _ in plan.entries)}
    return np.stack([sources[scenario][year - YEARS[0], :, lat[:, None], lon, :].transpose(2, 0, 1, 3)
                     for scenario, year in plan.entries])


def frequencies(plan: AnalogPlan) -> np.ndarray:
    weights = np.zeros((len(YEARS), len(plan.entries)), dtype=np.float32)
    np.add.at(weights, (np.arange(len(YEARS))[:, None], plan.assignments), 1. / plan.assignments.shape[1])
    return weights


def mean_over_members(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.einsum("yd,dmij->ymij", weights, values, optimize=True)


def temperature_adjustments(
    root: Path, training: tuple[str, ...], state: ClimateState, plan: AnalogPlan, fitted: dict[str,ThermalMoments],
    center: float, weights: np.ndarray, lat: np.ndarray, lon: np.ndarray, mode: str,
) -> dict[str, np.ndarray]:
    output = {}
    if mode == "curvature":
        training_signal = np.concatenate([state.training[name][state.training_years] for name in training]) - center
        positive = np.maximum(training_signal, 0.)
        rate = np.dot(training_signal, positive) / np.dot(training_signal, training_signal)
        intercept = positive.mean()
        shape = positive - intercept - rate * training_signal
        forecast_signal = state.projected - center
        forecast_shape = np.maximum(forecast_signal, 0.) - intercept - rate * forecast_signal
    for name in THERMAL:
        temperature = fitted[name]
        means = donor_months(root, plan, name, lat, lon)[...,0]
        predicted = temperature.position + temperature.trend * (plan.states[:, None, None, None] - center)
        offset = -.70 * mean_over_members((means - predicted).astype(np.float32), weights)
        if mode == "curvature":
            samples = monthly_tile(root, training, name, lat, lon, state.training_years)[...,0]
            if shape @ shape > .05:
                curve = seasonal_slope(samples, shape).clip(-2.,2.)
                offset += (.50 * curve * forecast_shape[:, None, None, None]).clip(-1.25,1.25).astype(np.float32)
        if mode == "coherent":
            residuals = []
            for scenario in training:
                months = monthly_tile(root, (scenario,), name, lat, lon, state.training_years)[...,0]
                regional = temperature.position + temperature.trend * (
                    state.training[scenario][state.training_years, None, None, None] - center
                )
                departures = months - regional
                filtered = gaussian_filter1d(departures, 5, axis=0, mode="nearest")
                if len(filtered) != len(YEARS):
                    raise ValueError("Synchronized residuals require the full years of the other scenarios")
                residuals.append(filtered)
            average = np.mean(residuals, axis=0)
            agreement = np.abs(average) / (.20 + np.mean(np.abs(residuals), axis=0))
            offset += (.55 * average * agreement).clip(-1.5, 1.5).astype(np.float32)
        output[name] = offset.clip(-2.5, 2.5)
    return output


def odds(probability: np.ndarray) -> np.ndarray:
    return logit(np.clip(probability, .008, .992))


def estimate_rain_anchors(
    root: Path, training: tuple[str, ...], state: ClimateState, plan: AnalogPlan, center: float,
    weights: np.ndarray, lat: np.ndarray, lon: np.ndarray,
) -> tuple[RainAnchor,RainAnchor]:
    raw = monthly_tile(root, training, "pr", lat, lon, state.training_years)
    observed = donor_months(root, plan, "pr", lat, lon)
    signal = np.concatenate([state.training[name][state.training_years] for name in training]) - center
    anchors = []
    for lower, index, upper in ((1,2,3),(5,6,7)):
        position = raw[...,index].mean(axis=0)
        trend = seasonal_slope(raw[...,index], signal).clip(-.14,.14)
        across_lower = raw[...,lower].mean(axis=0)
        across_upper = raw[...,upper].mean(axis=0)
        density = ((odds(across_upper) - odds(across_lower)) / np.log(4.)).clip(-6.,-.30)
        support = ((across_lower - across_upper) / .10).clip(0.,1.)
        donor_fit = np.clip(position + trend*(plan.states[:,None,None,None]-center), .008,.992).astype(np.float32)
        predicted = mean_over_members(donor_fit, weights)
        empirical = mean_over_members(observed[...,index], weights)
        correction = (.62 * support * (odds(predicted) - odds(empirical)) / density).clip(-.40,.40)
        anchors.append(RainAnchor(position, trend, density.astype(np.float32), support, correction))
    return anchors[0], anchors[1]


def train_tile(
    root: Path, training: tuple[str, ...], state: ClimateState, plan: AnalogPlan, strategy: Strategy,
    lat: np.ndarray, lon: np.ndarray,
    ancillary_training: tuple[str, ...] | None = None,
    include_ancillary: bool = True,
) -> DailyTileModel:
    available = ancillary_training or ancillary_sources(root,training)
    moments = estimate_tile_moments(root, training, state, lat, lon, ancillary_training=available)
    weather = {name: daily_arrays(root, plan, name, lat, lon) for name in (*THERMAL,"pr")}
    auxiliary = None
    if include_ancillary:
        aux = plan if available==training else ancillary_plan(plan,state,available)
        for name in VARIABLES:
            if name not in weather:
                weather[name] = daily_arrays(root,aux,name,lat,lon)
        if aux is not plan:
            auxiliary = aux.states
    weights = frequencies(plan)
    center = moments[3]
    thermal = {} if strategy.thermal == "base" else temperature_adjustments(
        root, training, state, plan, moments[0], center, weights, lat, lon, strategy.thermal,
    )
    anchors = None if strategy.rain == "base" else estimate_rain_anchors(
        root, training, state, plan, center, weights, lat, lon,
    )
    rain_weight = None
    if strategy.rain == "gated":
        trajectories = np.stack([state.training[name] for name in training])
        lower, upper = trajectories.min(axis=0), trajectories.max(axis=0)
        distance = np.maximum(lower - state.projected, state.projected - upper).clip(0.)
        # Local wet-day trends are best supported between the observed forcing paths.
        rain_weight = (.65 * np.exp(-.5 * (distance / .40) ** 2)).astype(np.float32)
    return DailyTileModel(moments, weather, Calibration(thermal,anchors,rain_weight),auxiliary)


def rain_cutoff(
    anchor: RainAnchor, base: float, year: np.ndarray, month: np.ndarray, center: float,
    target: np.ndarray, donor: np.ndarray,
) -> np.ndarray:
    seasonal_mean = anchor.position[month]
    slope = anchor.trend[month]
    target_wetness = seasonal_mean + slope * (target[:, None, None] - center)
    donor_wetness = seasonal_mean[None,...] + slope[None,...] * (donor[:,:,None,None] - center)
    dynamic = .65 * anchor.support[month] * (odds(target_wetness) - odds(donor_wetness)) / anchor.density[month]
    shift = dynamic + anchor.ensemble_offset[year,month]
    return base * np.exp(shift.clip(-.55,.55))


def project_rain(
    model: DailyTileModel, selected: np.ndarray, days: np.ndarray, month: np.ndarray, year: np.ndarray,
    donor: np.ndarray, target: np.ndarray,
) -> np.ndarray:
    anchors = model.corrections.rain
    result = np.empty((len(selected), len(days), *model.weather["pr"].shape[-2:]), dtype=np.float32)
    scale = model.moments[1].intensity_trend
    center = model.moments[3]
    for start in range(0, len(days), 730):
        block = slice(start,start+730)
        now, current_month = year[block], month[block]
        local_donor, local_target = donor[:,block], target[block]
        p1 = rain_cutoff(anchors[0],1.,now,current_month,center,local_target,local_donor)
        p10 = rain_cutoff(anchors[1],10.,now,current_month,center,local_target,local_donor)
        wet_slope = 9. / (p10-p1)
        similar = (local_target[None,:] - local_donor).astype(np.float32)
        tail = np.exp((.33 * scale[current_month] * similar[:,:,None,None]).clip(-.35,.35))
        rain = model.weather["pr"][selected[:,block], days[None,block]] * 86400.
        adjusted = np.where(rain <= p1, rain / p1,
                            1. + (np.minimum(rain,p10)-p1)*wet_slope + np.maximum(rain-p10,0.)*wet_slope*tail)
        result[:,block] = np.maximum(adjusted, 0.) / 86400.
    return result


def forecast_field(
    name: str, model: DailyTileModel, selected: np.ndarray, days: np.ndarray, months: np.ndarray,
    years: np.ndarray, donor: np.ndarray, target: np.ndarray,
) -> np.ndarray:
    if name == "pr" and model.corrections.rain is not None:
        anchored = project_rain(model, selected, days, months, years, donor, target)
        if model.corrections.rain_weight is None:
            return anchored
        base = project_field(name,model.weather[name],selected,days,months,donor,target,model.moments,True)
        for start in range(0, len(days), 730):
            block = slice(start, start+730)
            weight = model.corrections.rain_weight[years[block], None, None]
            base[:,block] += weight * (anchored[:,block] - base[:,block])
        return base
    if name not in (*THERMAL,"pr") and model.ancillary_states is not None:
        donor = model.ancillary_states[selected]
    value = project_field(name,model.weather[name],selected,days,months,donor,target,model.moments,True)
    if name in model.corrections.thermal:
        offset = model.corrections.thermal[name]
        for start in range(0, len(days), 730):
            block = slice(start, start+730)
            value[:,block] += offset[years[block], months[block]]
    return value
