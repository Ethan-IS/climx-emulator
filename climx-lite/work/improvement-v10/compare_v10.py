"""Compare complete native holdouts and report which weather changes generalize."""
from __future__ import annotations

import argparse
import hashlib

import numpy as np
import xarray as xr

from run_temperature import (
    ADDITIONAL_HOLDOUT, CLIMX_INDEX_COLUMNS, HERE, RAIN, THERMAL_COLUMNS, TRAIN_SCENARIOS, V8,
    baseline_paths, read, rnNSE, sampled_score, skill_summary, tile_files, write_json,
)

INITIAL = "initialized"
REGIONAL = "initialized-region"
BALANCED = "weather-balanced"


def scores(path):
    run = read(path)
    return {model: skill_summary(values) for model, values in run["scores"].items()}


def region_delta(observed, control, forecast, latitude, longitude):
    mask, native = rnNSE._decode_mask()
    area = np.broadcast_to(np.cos(np.deg2rad(native[latitude]))[:, None], (len(latitude), len(longitude))).ravel()
    groups = mask[latitude[:, None], longitude].ravel()
    values = {}
    for name in CLIMX_INDEX_COLUMNS:
        observations = observed[name].transpose("time", "lat", "lon").fillna(0).values.reshape(len(observed.time), -1)
        before = control[name].transpose("time", "lat", "lon").fillna(0).values.reshape(len(observed.time), -1)
        after = forecast[name].transpose("time", "lat", "lon").fillna(0).values.reshape(len(observed.time), -1)
        variance = np.var(observations.astype(np.float64), axis=0)
        old = np.mean(np.square(observations - before.astype(np.float64)), axis=0)
        new = np.mean(np.square(observations - after.astype(np.float64)), axis=0)
        active = (groups >= 0) & (variance > rnNSE._VAR_EPS_SQ)
        delta = 2. * variance[active] * (old[active] - new[active]) / (
            (variance[active] + old[active]) * (variance[active] + new[active]))
        values[name] = {}
        for region in np.unique(groups[active]):
            target = groups[active] == region
            values[name][str(region)] = float(np.average(delta[target], weights=area[active][target]))
    return values


def check(directory, candidate):
    study = read(directory / "run.json")
    manifest = study["configuration"]
    target = manifest["target"]
    train = [case for case in TRAIN_SCENARIOS if case != target]
    if any(manifest[key] != train for key in ("train", "ancillary_training", "fitted_gmst_from", "donor_sources")):
        raise ValueError(f"{candidate} included a held-out scenario in fitting")
    if manifest["members"] != 48 or manifest["tile_rows"] != list(range(0, 48, 6)):
        raise ValueError("Only complete paired validation grids are comparable")
    thermal, (rain, rain_name), truth = baseline_paths(target)
    rows = manifest["tile_rows"]
    source = xr.merge([tile_files(thermal, V8, rows)[list(THERMAL_COLUMNS)],
                       tile_files(rain, rain_name, rows)[list(RAIN)]], join="exact")
    observed = tile_files(truth, "truth", rows)
    candidate_weather = tile_files(directory, candidate, rows)
    coords = np.asarray(manifest["used_latitude_indices"]), np.asarray(manifest["longitude_indices"])
    from climx_native import sampled_score as official
    after, before = official(observed, candidate_weather, *coords), official(observed, source, *coords)
    for name, result in (("v8", before), (candidate, after)):
        saved = study["scores"][name]
        if set(saved) != set(result):
            raise ValueError("The saved results used a different set of scored variables")
        np.testing.assert_allclose(list(saved.values()), [result[key] for key in saved], rtol=0., atol=3.e-10)
    known_v7 = None
    if target != ADDITIONAL_HOLDOUT:
        known_v7 = official(observed, tile_files(rain, "v7", rows), *coords)
    index_deltas = {index: after[index] - before[index] for index in CLIMX_INDEX_COLUMNS}
    used_mask = rnNSE._decode_mask()[0][coords[0][:, None], coords[1]]
    data = {
        "baseline": skill_summary(before), "candidate": skill_summary(after), "delta": after["nNSE"] - before["nNSE"],
        "against_v7": None if known_v7 is None else after["nNSE"] - known_v7["nNSE"],
        "v7": None if known_v7 is None else skill_summary(known_v7),
        "training": train, "land_cells": int(np.sum(used_mask >= 0)),
        "ar6_regions": int(np.unique(used_mask[used_mask >= 0]).size), "members": manifest["members"],
        "index_deltas_from_v8": index_deltas, "regions_by_index": region_delta(observed, source, candidate_weather, *coords),
        "exact_official_metric_confirmation": True,
        "source_record_sha256": hashlib.sha256((directory / "run.json").read_bytes()).hexdigest(),
        "elapsed_seconds": study["elapsed_seconds"],
    }
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=(INITIAL, REGIONAL, BALANCED), required=True)
    parser.add_argument("--trials", type=str, required=True)
    parser.add_argument("--out", type=type(HERE), required=True)
    parser.add_argument("--cases", nargs="+", default=list(TRAIN_SCENARIOS), choices=TRAIN_SCENARIOS)
    args = parser.parse_args()
    outcomes = {case: check(HERE / args.trials.format(case=case), args.candidate) for case in args.cases}
    primary = [row for case, row in outcomes.items() if case != ADDITIONAL_HOLDOUT]
    folds = list(outcomes.values())
    means = {name: float(np.mean([row["delta"] for row in group])) for name, group in
             (("primary_delta", primary or folds), ("all_delta", folds))}
    metadata = {
        "method": args.candidate, **means, "train_exclusion_verified": True,
        "positive_folds": sum(row["delta"] > 0. for row in folds),
        "folds": outcomes,
    }
    write_json(args.out, metadata)
    print(args.candidate, means, [(case, row["delta"], row["against_v7"]) for case, row in outcomes.items()])


if __name__ == "__main__":
    main()
