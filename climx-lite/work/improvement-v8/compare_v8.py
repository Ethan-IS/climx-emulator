"""Compare V8 changes on the exact V7 native holdout cases."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from run_v8 import BASE, CLIMX_INDEX_COLUMNS, FIXED, HERE, RAIN, WORK, digest, read, skill_summary, write_json


CASES = ("ssp126", "ssp370")


def check(kind: str, prefix: Path) -> dict:
    original = read(WORK / "improvement-v7/paired-validation.json")
    results = {}
    for case in CASES:
        directory = prefix / f"{kind}-{case}"
        trial = read(directory / "run.json")
        config = trial["configuration"]
        sample = WORK / "improvement-v7" / f"validation-{case}"
        reference = read(sample / "configuration.json")
        if (any(reference[name] != config[name] for name in (*FIXED, "tile_rows"))
                or digest(sample / "configuration.json") != config["v7_reference_sha256"]):
            raise ValueError(f"{kind} changed the V7 matched setting for {case}")
        if not config["replay_rows"] or not all(
            read(directory / f"tile-{row:03d}-check.json")["exact_v7_replay"]
            for row in config["replay_rows"]
        ):
            raise ValueError("Expected a daily V7 replay in each held-out scenario")
        baseline = original["holdouts"][case]["scores"][BASE]
        scores = trial["scores"]
        assert set(scores) == {BASE, *config["candidates"]}
        np.testing.assert_allclose([scores[BASE][key] for key in CLIMX_INDEX_COLUMNS],
                                   [baseline[key] for key in CLIMX_INDEX_COLUMNS], atol=1e-12, rtol=0.)
        untouched = RAIN if kind == "temperature" else tuple(col for col in CLIMX_INDEX_COLUMNS if col not in RAIN)
        for candidate in config["candidates"]:
            np.testing.assert_array_equal([scores[candidate][key] for key in untouched],
                                          [scores[BASE][key] for key in untouched])
        results[case] = {**trial, "native_land_cells": original["holdouts"][case]["land_cells"],
                         "ar6_regions": original["holdouts"][case]["land_regions"]}
    return results


def select(records: dict, require_both: bool = False) -> dict:
    baseline = [records[case]["scores"][BASE]["nNSE"] for case in CASES]
    improvements = {
        name: [records[case]["scores"][name]["nNSE"] - score for case, score in zip(CASES, baseline, strict=True)]
        for name in records[CASES[0]]["configuration"]["candidates"]
    }
    measured = max(improvements, key=lambda name: (min(improvements[name]) > 0, np.mean(improvements[name])))
    measured_deltas = improvements[measured]
    selected = measured if np.mean(measured_deltas) > 0. and (not require_both or min(measured_deltas) > 0.) else None
    return {"selected": selected, "best_tested": measured, "score_deltas_by_case": improvements,
            "mean_deltas": {name: float(np.mean(values)) for name, values in improvements.items()}}


def combine(temperature: dict, rain: dict) -> dict:
    selections = {"temperature": select(temperature), "rain": select(rain, require_both=True)}
    folds = {}
    for case in CASES:
        temp = temperature[case]["scores"]
        precip = rain[case]["scores"]
        t = selections["temperature"]["selected"] or BASE
        r = selections["rain"]["selected"] or BASE
        combo = {name: (precip[r] if name in RAIN else temp[t])[name] for name in CLIMX_INDEX_COLUMNS}
        combo["nNSE"] = float(np.mean(list(combo.values())))
        merged = dict(temp)
        merged.update({name: values for name, values in precip.items() if name != BASE})
        merged["v8"] = combo
        folds[case] = {name: {**values, **skill_summary(values)} for name, values in merged.items()}
    averages = {
        name: {key: float(np.mean([folds[case][name][key] for case in CASES])) for key in values}
        for name, values in folds[CASES[0]].items()
    }
    return {"selections": selections, "folds": folds, "averages": averages,
            "matched": {"scenarios": CASES, "members": temperature[CASES[0]]["configuration"]["members"],
                        "land_cells": temperature[CASES[0]]["native_land_cells"],
                        "ar6_regions": temperature[CASES[0]]["ar6_regions"]},
            "components": {"temperature": temperature, "rain": rain}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("temperature", "rain", "both"))
    parser.add_argument("--runs", type=Path, default=HERE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.component == "both":
        result = combine(check("temperature", args.runs), check("rain", args.runs))
        print({name: {key: values[key] for key in ("nNSE", "temperature", "precipitation")}
               for name, values in result["averages"].items()}, flush=True)
    else:
        result = select(check(args.component, args.runs), require_both=args.component == "rain")
        print(result, flush=True)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
