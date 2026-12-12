"""Compare training-only models for the monthly weather threshold probabilities."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import ndtr

from prepare_thresholds import LITE, LITE_STAGE, MONTH_LENGTHS, TEMPERATURE_THRESHOLDS, TRAIN_SCENARIOS
from calibrate_daily import ClimateFit, climate_fit, climate_probability, observed_probability
from climx_analog import rnNSE, write_json
from future_model import learn_gmst, monthly_tile, seasonal_slope


def conditional_temperature(samples: np.ndarray, actual: np.ndarray,
                            climate: ClimateFit, threshold: float) -> np.ndarray:
    means = samples[..., 0]
    departures = np.log(np.maximum(samples[..., 1], .25))
    mean_base = means.mean(axis=0)
    std_base = departures.mean(axis=0)
    mean_slope = seasonal_slope(means, climate.training).clip(-1.5, 6.)
    std_slope = seasonal_slope(departures, climate.training).clip(-.30, .30)
    fit = climate.training[:, None, None, None]
    projected = climate.forecast[:, None, None, None]
    expected_mean = mean_base + mean_slope * projected
    expected_spread = std_base + std_slope * projected
    kernel = climate.kernel
    expected_mean += .65 * np.einsum("yt,tmij->ymij", kernel, means - mean_base - mean_slope * fit, optimize=True)
    expected_spread += .45 * np.einsum("yt,tmij->ymij", kernel, departures - std_base - std_slope * fit, optimize=True)
    training_normal = ndtr((means - threshold) / np.exp(departures))
    forecast_normal = ndtr((expected_mean - threshold) / np.exp(expected_spread))
    residual = np.einsum("yt,tmij->ymij", kernel, actual - training_normal, optimize=True)
    return np.clip(forecast_normal + .60 * residual, 0., 1.)


def conditional_rain(wet: np.ndarray, heavy: np.ndarray, fit: ClimateFit) -> np.ndarray:
    nearby_wet = np.einsum("yt,tmij->ymij", fit.kernel, wet, optimize=True)
    nearby_heavy = np.einsum("yt,tmij->ymij", fit.kernel, heavy, optimize=True)
    pooled_fraction = (heavy.mean(axis=0) + .001) / (wet.mean(axis=0) + .010)
    conditional = (nearby_heavy + .05 * pooled_fraction) / (nearby_wet + .05)
    return climate_probability(wet, fit, "pr") * conditional.clip(0., 1.)


def errors(actual: np.ndarray, forecast: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    residual = actual - forecast
    monthly = float(np.sqrt(np.average(np.square(residual).mean(axis=(0, 1)), weights=weights)))
    annual = np.sum(residual * MONTH_LENGTHS[:, :, None, None], axis=1)
    annual_days = float(np.sqrt(np.average(np.square(annual).mean(axis=0), weights=weights)))
    return monthly, annual_days


def main() -> None:
    mask, latitude = rnNSE._decode_mask()
    area = np.cos(np.deg2rad(latitude))[:, None]
    weights = np.sum(((mask >= 0) * area).reshape(12, 16, 18, 16), axis=(1, 3))
    lat, lon = np.arange(12), np.arange(18)
    evidence = {}
    for target in TRAIN_SCENARIOS:
        cases = tuple(case for case in TRAIN_SCENARIOS if case != target)
        state = learn_gmst(cases, target, native=LITE_STAGE, lite=LITE)
        climate = climate_fit(state, cases)
        case_errors = {}
        for name in ("tasmin", "tasmax", "pr"):
            observed = observed_probability(LITE_STAGE, cases, name, lat, lon, state.training_years)
            actual = observed_probability(LITE_STAGE, (target,), name, lat, lon, state.training_years)
            regularized = climate_probability(observed, climate, name)
            if name in TEMPERATURE_THRESHOLDS:
                data = monthly_tile(LITE_STAGE, cases, name, lat, lon, state.training_years)
                alternate = conditional_temperature(data, observed, climate, TEMPERATURE_THRESHOLDS[name])
            else:
                data = monthly_tile(LITE_STAGE, cases, name, lat, lon, state.training_years)
                alternate = conditional_rain(data[..., 2], observed, climate)
            expected_shape = np.broadcast_to(observed.mean(axis=0), actual.shape)
            variants = {"training_climatology": expected_shape, "probability": regularized,
                        "conditional_distribution": alternate}
            case_errors[name] = {}
            for key, value in variants.items():
                monthly, annual = errors(actual, value, weights)
                case_errors[name][key] = {"monthly_probability_rmse": monthly, "annual_days_rmse": annual}
        evidence[target] = case_errors
        print(target, {name: {method: round(values["annual_days_rmse"], 3) for method, values in stats.items()}
                       for name, stats in case_errors.items()}, flush=True)
    write_json(Path(__file__).with_name("probability-diagnostic.json"), {"holdouts": evidence})


if __name__ == "__main__":
    main()
