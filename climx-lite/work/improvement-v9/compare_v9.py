"""Select V9 on the original V8 folds, then score the untouched SSP5-8.5 holdout."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from reference_v9 import ADDITIONAL_HOLDOUT, HERE, V8_TEMPERATURE, WORK, matched_jobs, v7_reference
from run_v8 import (
    CLIMX_INDEX_COLUMNS, FIXED, RAIN, digest, files_to_dataset, read, sampled_score, skill_summary, write_json,
)
from run_v9 import BASE, SOURCE_FILES
from rain_margins import MARGINAL_MODES, MARGINAL_SOURCES, MODE as MARGINAL_MODE, SUPPORTED, forcing_confidence
from climx_analog import rnNSE


CASES = ("ssp126", "ssp370")
V8_VALIDATION = WORK / "improvement-v8/paired-validation.json"
COMMENSURATE = ("target", "train", "forcing_only_training", "ancillary_training", "fitted_gmst_from",
                "donor_sources", "latitude_indices", "longitude_indices", "members", "batch", "tile_size",
                "tile_rows", "daily_projection", "index_years", "rain_training")


def read_run(directory: Path) -> dict:
    run = read(directory / "run.json")["configuration"]
    marginal = len(run["aerosol_methods"]) == 1 and run["aerosol_methods"][0] in MARGINAL_MODES
    expected_files = MARGINAL_SOURCES if marginal else SOURCE_FILES
    if set(run["v9_sources"]) != set(expected_files):
        raise ValueError("Incomplete V9 source provenance")
    for name, expected in run["v9_sources"].items():
        source = WORK / name
        legacy = source.parent / "experiment-sources" / source.name
        preserved = (run["aerosol_methods"] == [MARGINAL_MODE] and source.name == "rain_margins.py"
                     and legacy.is_file() and digest(legacy) == expected)
        if digest(source) != expected and not preserved:
            raise ValueError(f"Forecast source changed after inference: {name}")
    return run


def geography(config: dict):
    lat, lon = map(np.asarray, (config["latitude_indices"], config["longitude_indices"]))
    land, _ = rnNSE._decode_mask()
    sample = land[np.ix_(lat, lon)]
    how_many = int((sample >= 0).sum())
    regions = len(np.unique(sample[sample >= 0]))
    return lat, lon, how_many, int(regions)


def compare(truth, base, directory: Path, ntiles: int, config: dict, baseline_expected: dict | None) -> dict:
    lat, lon, cells, regions = geography(config)
    old = sampled_score(truth, base, lat, lon)
    if baseline_expected is not None:
        np.testing.assert_allclose(
            [old[name] for name in CLIMX_INDEX_COLUMNS], [baseline_expected[name] for name in CLIMX_INDEX_COLUMNS],
            atol=1e-10, rtol=0.,
        )
    scores = {BASE: {**old, **skill_summary(old)}}
    for name in config["aerosol_methods"]:
        rain = files_to_dataset(directory, name, ntiles)
        if set(rain.data_vars) != set(RAIN):
            raise ValueError("The new model must forecast the same six daily-rain-derived indices")
        current = xr.merge([base.drop_vars(list(RAIN)), rain], join="exact")[list(CLIMX_INDEX_COLUMNS)]
        result = sampled_score(truth, current, lat, lon)
        np.testing.assert_array_equal([old[index] for index in CLIMX_INDEX_COLUMNS if index not in RAIN],
                                      [result[index] for index in CLIMX_INDEX_COLUMNS if index not in RAIN])
        scores[name] = {**result, **skill_summary(result)}
    return {"scores": scores, "land_cells": cells, "ar6_regions": regions, "configuration": config}


def primary_case(case: str, directory: Path, original: dict) -> dict:
    config = read_run(directory)
    known = original["components"]["temperature"][case]["configuration"]
    if any(config[key] != known[key] for key in (*FIXED, "tile_rows", "index_years")):
        raise ValueError(f"The V8 validation settings changed for {case}")
    if not config["replay_rows"] or not all(
        read(directory / f"tile-{row:03d}-check.json")["exact_v8_rain_replay"] for row in config["replay_rows"]
    ):
        raise ValueError("At least one complete tile must reproduce V8 rain exactly")
    ntiles = len(config["tile_rows"])
    truth = files_to_dataset(WORK / "improvement-v4" / f"native-{case}", "truth", ntiles)
    temperature = files_to_dataset(WORK / "improvement-v8" / f"temperature-{case}", V8_TEMPERATURE, ntiles)
    rain = files_to_dataset(v7_reference(case), "v7", ntiles)[list(RAIN)]
    baseline = xr.merge([temperature, rain], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    return compare(truth, baseline, directory, ntiles, config, original["folds"][case][BASE])


def locked_primary(answers: dict) -> dict:
    base = answers[CASES[0]]
    keys = tuple(base["scores"][BASE])
    averages = {}
    for name in base["scores"]:
        averages[name] = {key: float(np.mean([answers[case]["scores"][name][key] for case in CASES])) for key in keys}
    changes = {
        name: {case: answers[case]["scores"][name]["nNSE"] - answers[case]["scores"][BASE]["nNSE"] for case in CASES}
        for name in base["scores"] if name != BASE
    }
    selected = max(changes, key=lambda name: (
        min(changes[name].values()) > 0., averages[name]["nNSE"] - averages[BASE]["nNSE"]
    ))
    return {"selected": selected, "scenarios": list(CASES), "primary_folds": answers, "averages": averages,
            "candidate_deltas": changes, "land_cells": base["land_cells"], "ar6_regions": base["ar6_regions"],
            "members": base["configuration"]["members"], "selection_before_ssp585": True}


def compare_supported(report: dict, directory: Path, original: dict) -> None:
    for case, record in report.items():
        run = directory / f"validation-{case}"
        if (run / "run.json").is_file():
            supported = primary_case(case, run, original)
            if any(record["configuration"][key] != supported["configuration"][key] for key in COMMENSURATE):
                raise ValueError("The support-limited candidate altered a matched validation condition")
            record["scores"][SUPPORTED] = supported["scores"][SUPPORTED]
            record["supported_configuration"] = supported["configuration"]
            continue
        jobs, _ = matched_jobs(case, run, rows=[0])
        job, = jobs
        weights = forcing_confidence(job.core)
        if not np.all(weights == 1.) or MARGINAL_MODE not in record["scores"]:
            raise ValueError("A complete support-limited replay is required outside the active forcing envelope")
        record["scores"][SUPPORTED] = record["scores"][MARGINAL_MODE].copy()
        record["supported_identity"] = {
            "identical_daily_adjustment_to": MARGINAL_MODE,
            "full_strength_years": int(len(weights)),
            "minimum_weight": float(weights.min()),
        }


def additional_case(directory: Path, reference: Path, choice: dict) -> dict:
    config = read_run(directory)
    baseline_config = read(reference / "run.json")["configuration"]
    if any(config[key] != baseline_config[key] for key in COMMENSURATE):
        raise ValueError("The SSP5-8.5 experiment used mismatched V8 and V9 configurations")
    known = ("ssp126", "ssp370")
    if (config["target"] != ADDITIONAL_HOLDOUT or config["aerosol_methods"] != [choice["selected"]]
        or tuple(config["train"]) != known or tuple(config["fitted_gmst_from"]) != known
        or tuple(config["ancillary_training"]) != known or tuple(config["donor_sources"]) != known
        or tuple(config["rain_training"]) != known or tuple(config["aerosol_training"]) != known
        or config["forcing_only_training"] or config["aerosol_inference"]["scenario"] != ADDITIONAL_HOLDOUT
    ):
        raise ValueError("SSP5-8.5 must be withheld from fitted GMST, aerosols, analogs, and observed weather")
    # Run output cannot feed the selection of a V9 candidate.
    ntiles = len(config["tile_rows"])
    truth = files_to_dataset(reference, "truth", ntiles)
    temperature = files_to_dataset(reference, V8_TEMPERATURE, ntiles)
    rain = files_to_dataset(directory, BASE, ntiles)
    baseline = xr.merge([temperature, rain], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    result = compare(truth, baseline, directory, ntiles, config, None)
    result["withheld_scenario"] = ADDITIONAL_HOLDOUT
    result["training_scenarios"] = list(known)
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=HERE)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--selection", type=Path, help="Model selection locked before the third evaluation")
    cli.add_argument("--margins", type=Path, help="Additional seasonal-mean precipitation validation directory")
    cli.add_argument("--supported", type=Path, help="Support-limited seasonal precipitation validation directory")
    cli.add_argument("--ssp585-reference", type=Path, default=HERE / "reference-ssp585")
    args = cli.parse_args()
    if args.selection:
        result = read(args.selection)
        fold = additional_case(args.runs / "validation-ssp585", args.ssp585_reference, result)
        result.update(ssp585=fold, prior_selection_sha256=digest(args.selection))
        for name, score in fold["scores"].items():
            print("ssp585", name, {key: score[key] for key in ("nNSE", "precipitation")}, flush=True)
    else:
        old = read(V8_VALIDATION)
        report = {case: primary_case(case, args.runs / f"validation-{case}", old) for case in CASES}
        if args.margins:
            for case, existing in report.items():
                alternate = primary_case(case, args.margins / f"validation-{case}", old)
                if any(existing["configuration"][key] != alternate["configuration"][key] for key in COMMENSURATE):
                    raise ValueError("Seasonal-margin candidate used a different validation setting")
                existing["scores"][MARGINAL_MODE] = alternate["scores"][MARGINAL_MODE]
                existing["margins_configuration"] = alternate["configuration"]
        if args.supported:
            compare_supported(report, args.supported, old)
        result = locked_primary(report)
        for name, score in result["averages"].items():
            print(name, {key: score[key] for key in ("nNSE", "precipitation")}, flush=True)
        print("Locked V9 method", result["selected"], result["candidate_deltas"], flush=True)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
