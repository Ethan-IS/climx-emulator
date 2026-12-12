"""Measure the two changes separately on the fixed V5 holdouts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run_v6 import ADDED_SCENARIO, CONTROL, HERE, JOINT, WORK, write_json


NATIVE_CASES = ("ssp126", "ssp370")
LITE_CASES = (*NATIVE_CASES, ADDED_SCENARIO)
SETTINGS = ("resolution", "target", "release", "latitude_indices", "longitude_indices", "members", "batch", "tile_size")
NAMES = {"v5": "V5", "events_only": "서리·여름일 보정만", "data_only": "원해상도 SSP5-8.5만 추가",
         "v6": "V6 두 변경 적용"}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def check_conditions(previous: dict, trial: dict, scope: str) -> None:
    for name in SETTINGS:
        if previous[name] != trial[name]:
            raise ValueError(f"{scope} changed the V5 comparison setting {name}")


def paired_scores(data: Path) -> dict:
    old = read(WORK / "improvement-v5/paired-validation-final.json")
    methods = read(WORK / "improvement-next/thermal-trial-comparison.json")
    current_event_source = hashlib.sha256((WORK / "improvement-next/temperature_events.py").read_bytes()).hexdigest()
    native, lite = {}, {}
    for grid, cases in (("native", NATIVE_CASES), ("lite", LITE_CASES)):
        for case in cases:
            scope = f"{grid}/{case}"
            previous = old["folds"][scope]
            control = previous["scores"][old["selected"]]["indices"]
            event_path = WORK / "improvement-next" / f"events-trial-{grid}-{case}" / "run.json"
            event_run = read(event_path)
            check_conditions(previous["configuration"], event_run["configuration"], scope)
            if event_run["configuration"]["candidate_sources"]["temperature_events.py"] != current_event_source:
                raise ValueError("The event-only comparison used different daily weather code")
            replayed = event_run["scores"]["v5-replay"]["indices"]
            if replayed.keys() != control.keys():
                raise ValueError(f"The event-only replay changed the official metrics in {scope}")
            for index, expected in control.items():
                np.testing.assert_allclose(replayed[index], expected, atol=1e-12, rtol=0.)
            events_only = event_run["scores"]["event-frequency"]["indices"]
            if events_only != methods["folds"][scope]["event-frequency"]:
                raise ValueError("The recorded event-only result differs from the paired replay")
            values = {"v5": control, "events_only": events_only}
            if grid == "native":
                weather = read(data / f"extended-{case}" / "run.json")
                config = weather["configuration"]
                check_conditions(previous["configuration"], config, scope)
                if config["train"] != [*previous["configuration"]["train"], ADDED_SCENARIO]:
                    raise ValueError(f"{scope} added an unexpected source of daily weather")
                forcing = [name for name in previous["configuration"]["forcing_only_training"] if name != ADDED_SCENARIO]
                if config["forcing_only_training"] != forcing or case in {*config["train"], *forcing}:
                    raise ValueError(f"{scope} changed unrelated forcing inputs or used a holdout")
                values.update(data_only=weather["scores"][CONTROL]["indices"], v6=weather["scores"][JOINT]["indices"])
                native[case] = values
            else:
                lite[case] = values
    return {"native": native, "lite": lite}


def mean_scores(dataset: dict) -> dict:
    folds = tuple(dataset.values())
    return {
        name: {index: float(np.mean([fold[name][index] for fold in folds])) for index in values}
        for name, values in folds[0].items()
    }


def effects(scores: dict) -> dict:
    result = {}
    for index in scores["v5"]:
        v5, events, raw, joint = (scores[name][index] for name in ("v5", "events_only", "data_only", "v6"))
        result[index] = {"data_without_events": raw-v5, "events_without_data": events-v5,
                         "events_with_data": joint-raw, "data_with_events": joint-events,
                         "combined": joint-v5, "interaction": joint-raw-events+v5}
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=HERE)
    cli.add_argument("--out", type=Path, default=HERE / "paired-validation.json")
    args = cli.parse_args()
    all_scores = paired_scores(args.data)
    averages = {grid: mean_scores(folds) for grid, folds in all_scores.items()}
    differences = {case: effects(scores) for case, scores in all_scores["native"].items()}
    differences["average"] = effects(averages["native"])
    for scope, scores in all_scores.items():
        for case, fold in (*scores.items(), ("average", averages[scope])):
            baseline = fold["v5"]["nNSE"]
            values = ", ".join(f"{NAMES[name]} {row['nNSE']:.8f} ({row['nNSE']-baseline:+.8f})"
                               for name, row in fold.items())
            print(f"{scope}/{case}  {values}", flush=True)
    print(json.dumps(differences["average"]["nNSE"], indent=2), flush=True)
    write_json(args.out, {"paired_scores": all_scores, "averages": averages, "native_effects": differences})


if __name__ == "__main__":
    main()
