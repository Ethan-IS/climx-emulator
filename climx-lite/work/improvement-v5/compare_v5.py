"""Summarize paired V5 experiments and check that all V4 scores are reproducible."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from run_v5 import CLIMX_INDEX_COLUMNS, INDICES_BY_FIELD, WORK, skill_summary, write_json


HERE = Path(__file__).resolve().parent
CASES = (("native", "ssp126"), ("native", "ssp370"),
         ("lite", "ssp126"), ("lite", "ssp370"), ("lite", "ssp585"))


def aggregate(folds: dict) -> dict:
    scores = defaultdict(list)
    for fold, result in folds.items():
        resolution = fold.split("/")[0]
        for variant, values in result["scores"].items():
            scores[resolution, variant].append(values["indices"])
    return {
        resolution: {
            variant: {index: float(np.mean([fold[index] for fold in entries]))
                      for index in ("nNSE", *CLIMX_INDEX_COLUMNS)}
            for (grid, variant), entries in scores.items()
            if grid == resolution
        }
        for resolution in {grid for grid, _ in scores}
    }


def estimate_thermal_combinations(scores: dict) -> dict:
    thermal = scores["cold-tail+warm-tail"]["indices"]
    before = scores["v4"]["indices"]
    rain_options = [name for name in scores if name not in {"v4", "cold-tail+warm-tail"}]
    proposals = {}
    for rain in ("", *rain_options):
        for tails in ("cold-tail", "warm-tail", "cold-tail+warm-tail"):
            fields = ("tasmin",) if tails == "cold-tail" else ("tasmax",) if tails == "warm-tail" else ("tasmin", "tasmax")
            merged = dict(scores[rain]["indices"] if rain else before)
            for field in fields:
                merged.update({index: thermal[index] for index in INDICES_BY_FIELD[field]})
            merged["nNSE"] = float(np.mean([merged[index] for index in CLIMX_INDEX_COLUMNS]))
            name = "+".join(filter(None, (rain, tails)))
            proposals[name] = {"indices": merged, "summary": skill_summary(merged)}
    return proposals


def report(trials: Path, follow_up: Path | None, chosen: str | None, shortlist: bool) -> dict:
    original = json.loads((WORK / "improvement-v4/experiments-final.json").read_text())
    folds = {}
    for resolution, case in CASES:
        key = f"{resolution}/{case}"
        record = json.loads((trials / f"trial-{resolution}-{case}/run.json").read_text())
        before = original["comparison"][key]["after"]
        for index, expected in before.items():
            np.testing.assert_allclose(record["scores"]["v4"]["indices"][index], expected, atol=1e-12, rtol=0.)
        if shortlist:
            estimates = estimate_thermal_combinations(record["scores"])
            record["scores"].update({name: result for name, result in estimates.items() if name not in record["scores"]})
        if follow_up:
            path = follow_up / f"trial-{resolution}-{case}/run.json"
            verified = json.loads(path.read_text())
            main, later = record["configuration"], verified["configuration"]
            fixed_settings = ("resolution", "target", "release", "train", "forcing_only_training", "members",
                              "batch", "latitude_indices", "longitude_indices", "baseline_calibration")
            if (any(main[field] != later[field] for field in fixed_settings) or
                    record["scores"]["v4"] != verified["scores"]["v4"]):
                raise ValueError(f"Follow-up validation conditions drifted for {key}")
            record["scores"].update(verified["scores"])
            record["execution_follow_up_seconds"] = verified["elapsed_seconds"]
        if chosen and chosen not in record["scores"]:
            raise ValueError(f"{key} has no paired score for the selected model")
        folds[key] = record
    averages = aggregate(folds)
    for resolution, variants in sorted(averages.items()):
        baseline = variants["v4"]["nNSE"]
        for name, measures in sorted(variants.items(), key=lambda item: -item[1]["nNSE"]):
            splits = [result["scores"][name]["indices"]["nNSE"] - result["scores"]["v4"]["indices"]["nNSE"]
                      for key, result in folds.items() if key.startswith(resolution) and name in result["scores"]]
            print(resolution, name, f"{measures['nNSE']:.8f}", f"{measures['nNSE'] - baseline:+.8f}",
                  [round(value, 7) for value in splits], flush=True)
    return {"selected": chosen, "combinations_require_direct_validation": shortlist, "averages": averages, "folds": folds}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trials", default=HERE, type=Path)
    cli.add_argument("--follow-up", type=Path)
    cli.add_argument("--selected")
    cli.add_argument("--shortlist", action="store_true")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.shortlist and (args.follow_up or args.selected):
        cli.error("Select only a directly validated model")
    write_json(args.out, report(args.trials, args.follow_up, args.selected, args.shortlist))


if __name__ == "__main__":
    main()
