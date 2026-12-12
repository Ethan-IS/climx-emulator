"""Screen longer climate-response lags and additional organizer forcings."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear

from run_temperature import HERE, LITE, NATIVE_STAGE, TEST_SCENARIO, TRAIN_SCENARIOS, write_json
from future_model import learn_gmst, observed_gmst
from climx_analog import causal_smooth, official_file
import h5py

GASES = ("CO2_LBC", "CH4_LBC", "N2O_LBC", "CFC11eq_LBC")
EMISSIONS = ("SO2", "SO4_PR", "BC_AX", "BC_N", "OM_NI")
HISTORY = "hist_train_1932_2014"
MODES = ("ghg-two-timescales", "ghg-halogens", "global-aerosols", "hemispheric-aerosols")


def forcing(case):
    suffix = case if case == HISTORY else (f"test_forcings_{case}" if case == TEST_SCENARIO else f"train_{case}")
    with h5py.File(official_file(LITE, suffix)) as weather:
        gases = np.stack([weather[name][0].astype(np.float64) for name in GASES], axis=-1)
        latitude = weather["lat"][:]
        weights = np.cos(np.deg2rad(latitude))
        aerosol = [weather[name][0].reshape(len(gases), 12, len(latitude), -1).mean(axis=(1, 3))
                   for name in EMISSIONS]
        aerosol = np.stack(aerosol, axis=-1)
        areas = np.stack([
            np.average(aerosol, weights=weights, axis=1),
            np.average(aerosol[:, latitude > 0], weights=weights[latitude > 0], axis=1),
            np.average(aerosol[:, latitude < 0], weights=weights[latitude < 0], axis=1),
        ], axis=1)
    return gases, areas


def drivers(gases, aerosols, mode):
    # Dimensionless forcing predictors. Fit all response magnitudes to the organizer's runs.
    response = np.column_stack((
        np.log(gases[:, 0] / gases[0, 0]), np.sqrt(gases[:, 1] / gases[0, 1]) - 1.,
        np.sqrt(gases[:, 2] / gases[0, 2]) - 1.,
    ))
    terms = [causal_smooth(response[:, index], lag)
             for index, lag in ((0, 2.), (0, 13.), (0, 45.), (1, 3.), (1, 18.), (2, 12.))]
    if mode != MODES[0]:
        terms.extend([causal_smooth(gases[:, 3] * 1.e9, lag) for lag in (3., 18.)])
    if mode in MODES[2:]:
        # Cooling from sulfur and organic emissions, warming from black carbon.
        signed = np.array([-1., -1., 1., 1., -1.])
        regional = [0] if mode == MODES[2] else [1, 2]
        for region in regional:
            local = np.log1p(aerosols[:, region] / np.maximum(np.median(aerosols[:, region], axis=0), 1.))
            terms.extend(causal_smooth(local[:, index], lag) * signed[index]
                         for index in range(len(EMISSIONS)) for lag in (3., 16.))
    return np.column_stack(terms)


def fit_gmst(historical, climate, observed, training, test, mode, options=(.003, .012, .045)):
    prefix = len(historical[0])
    historic_rows = climate["history_years"] - 1850
    archive = drivers(*historical, mode)[historic_rows]
    paths = {
        case: drivers(*(np.concatenate([a, b]) for a, b in zip(historical, observed[case], strict=True)), mode)[prefix:]
        for case in (*training, test)
    }
    data = np.concatenate([archive, *(paths[case] for case in training)])
    value = np.concatenate([climate["history"], *(climate[case] for case in training)])
    center, scale = data.mean(axis=0), data.std(axis=0).clip(.001)
    offset = float(value.mean())
    design = (data - center) / scale
    answers = {}
    for penalty in options:
        regularization = np.sqrt(len(data) * penalty) * np.eye(design.shape[-1])
        if mode in MODES[2:]:
            regularization[8:, 8:] *= 1.7
        regression = lsq_linear(np.vstack([design, regularization]),
                                np.r_[value - offset, np.zeros(design.shape[-1])], bounds=(0., np.inf))
        if not regression.success:
            raise ValueError(regression.message)
        response = {case: offset + ((array - center) / scale) @ regression.x for case, array in paths.items()}
        shared = np.mean([climate[case] - response[case] for case in training], axis=0)
        answers[f"{mode}/{penalty:.3f}"] = response[test] + .65 * gaussian_filter1d(shared, 5, mode="nearest")
    return answers


def screen():
    forcing_data = {name: forcing(name) for name in (*TRAIN_SCENARIOS, TEST_SCENARIO)}
    historical = forcing(HISTORY)
    climate = {name: observed_gmst(NATIVE_STAGE / name) for name in TRAIN_SCENARIOS}
    with np.load(NATIVE_STAGE / "native-historical-gmst.npz") as data:
        climate.update(history=data["temperature"], history_years=data["years"])
    table = {}
    for test in (*TRAIN_SCENARIOS, TEST_SCENARIO):
        training = tuple(case for case in TRAIN_SCENARIOS if case != test)
        base = learn_gmst(training, test, native=NATIVE_STAGE, lite=LITE).projected
        paths = {"v8": base}
        for mode in MODES:
            paths.update(fit_gmst(historical, climate, forcing_data, training, test, mode))
        if test in climate:
            table[test] = {}
            raw = climate[test]
            for name, value in paths.items():
                diff = value - raw
                table[test][name] = {
                    "rmse_kelvin": float(np.sqrt(np.mean(diff ** 2))),
                    "mean_bias_kelvin": float(diff.mean()),
                    "last_20_bias_kelvin": float(diff[-20:].mean()),
                    "offset_from_v8": float(np.mean(value - base)),
                }
        else:
            table[test] = {name: {
               "forecast_last_20_k": float(value[-20:].mean()), "offset_from_v8": float(np.mean(value - base))
            } for name, value in paths.items()}
    write_json(HERE / "forcing-response-screen.json", table)
    for case, values in table.items():
        best = sorted(values, key=lambda name: values[name].get("rmse_kelvin", 0.))[:4]
        print(case, {name: values[name] for name in dict.fromkeys(["v8", *best])})


if __name__ == "__main__":
    screen()
