"""Resolve the frozen V17 inputs and compare predictions on the same holdouts."""

import argparse
from pathlib import Path
import sys

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
V17 = HERE.parent / "improvement-v17"
sys.path.insert(0, str(V17))
from run_v17 import (
    CLIMX_INDEX_COLUMNS, COLUMNS, LOWER, UPPER, TEST_SCENARIO, TRAIN_SCENARIOS,
    baseline_paths, digest, geography, official_score, read, record, sampled_score,
    setup, tile_files, v16_forecast,
)
from seasonal_transition import SLOW_TRANSITION
from night_freeze import FROST
from run_temperature import RAIN

REFERENCE = "v17"
PERIODS = ((2015, 2100), (2015, 2099), (2015, 2057), (2058, 2099))
THERMAL = tuple(name for name in CLIMX_INDEX_COLUMNS if name not in RAIN)
ARCHIVE = V17 / "final-validation"
NATIVE = V17 / "native-final"
OUTPUT = HERE.parents[2] / "outputs"


def source_folder(case):
    return NATIVE if case == TEST_SCENARIO else ARCHIVE / case


def control(case, rows):
    inherited = v16_forecast(case, rows).drop_vars(list(COLUMNS))
    calibrated = tile_files(source_folder(case), FROST, rows)[list(COLUMNS)]
    return xr.merge((inherited, calibrated), join="exact")[list(CLIMX_INDEX_COLUMNS)]


def configuration(case, folder, args, section=LOWER):
    forwarded = argparse.Namespace(
        rows=args.rows, replay_rows=args.replay_rows, modes=(SLOW_TRANSITION,),
        index_years=args.index_years, full_horizon=False, reference_daylight=False,
    )
    jobs, settings, bias, phases = setup(case, folder, forwarded, section)
    path = source_folder(case) / "v17-configuration.json"
    reference = read(path)
    keys = ("target", "train", "members", "batch", "latitude_indices", "longitude_indices",
            "release", "donor_sources", "stationary_bias", "model_sources",
            "spatial_support", "v15_sources", "sources_v16", "weak_warming_weight")
    if (any(settings[k] != reference[k] for k in keys)
            or not set(settings["tile_rows"]).issubset(reference["tile_rows"])
            or case in settings["train"] or case in settings["donor_sources"]):
        raise ValueError(f"{case} does not match the frozen V17 split")
    settings["v17_input"] = digest(path)
    settings["v17_validation"] = digest(ARCHIVE / "run.json")
    return jobs, settings, bias, phases[SLOW_TRANSITION]


def compare(case, settings, model_outputs, exact=True):
    rows = settings["tile_rows"]
    a, b, region, _, count = geography(settings)
    previous = control(case, rows)
    truth = tile_files(baseline_paths(case)[-1], "truth", rows)
    forecasts = {REFERENCE: previous}
    for name, changes in model_outputs.items():
        xr.testing.assert_equal(changes.isel(time=[0]), previous[list(changes)].isel(time=[0]))
        forecasts[name] = xr.merge((previous.drop_vars(list(changes)), changes), join="exact")
    pinned = read(ARCHIVE / "run.json")["folds"][case]["scores"]
    scores = {}
    for start, end in PERIODS:
        tag = f"{start}-{end}"
        period = slice(f"{start}-01-01", f"{end}-01-01")
        observed = truth.sel(time=period)
        values = {}
        for name, forecast in forecasts.items():
            predicted = forecast.sel(time=period)
            result = official_score(observed, predicted, a, b)
            independent = sampled_score(observed, predicted, a, b)
            np.testing.assert_allclose(list(result.values()), [independent[k] for k in result], rtol=0, atol=1e-8)
            values[name] = result
        if exact:
            if (int(region.sum()), count, settings["members"]) != (1746, 46, 48):
                raise ValueError(f"Incorrect V17 holdout geometry: {case}")
            expected = pinned[tag][FROST]
            np.testing.assert_allclose([values[REFERENCE][k] for k in expected], list(expected.values()),
                                       atol=1e-8, rtol=0)
        scores[tag] = values
        print(case, tag, {name: round(result["nNSE"] - values[REFERENCE]["nNSE"], 8)
                          for name, result in values.items() if name != REFERENCE}, flush=True)
    return {"scores": scores, "land_cells": int(region.sum()), "regions": count}
