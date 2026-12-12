"""Summarize independently scored ClimX weather-calibration trials."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
LITE_CASES = ("ssp126", "ssp370", "ssp585")
CASES = {"lite": LITE_CASES, "native": ("ssp126", "ssp370")}
TARGETS = {"tasmin": "TR", "tasmax": "ID", "pr": "R10mm"}
FIELDS = {"tasmin": ("TNn", "TR", "CSDI"), "tasmax": ("TXx", "ID", "WSDI"),
          "pr": ("Rx5day", "R95p", "R10mm", "SDII")}
OPTIONS = {"tasmin": {"mean": "temperature-mean", "probability": "temperature-frequency",
                      "seasonal-mean": "night-seasonal-mean", "seasonal-frequency": "night-seasonal-frequency",
                      "distribution": "night-distribution"},
           "tasmax": {"mean": "temperature-mean", "probability": "temperature-frequency"},
           "pr": {"probability": "rain-frequency", "conservative": "rain-conservative",
                  "strong": "rain-strong", "seasonal-frequency": "rain-seasonal"}}


def collect() -> dict:
    found = {}
    for resolution, cases in CASES.items():
        for case in cases:
            folder = ROOT / f"{resolution}-{case}"
            if (folder / "run.json").is_file():
                record = json.loads((folder / "run.json").read_text())
                for prefix in ("refine", "extra", "joint"):
                    source = ROOT / f"{prefix}-{resolution}-{case}" / "run.json"
                    if source.is_file():
                        followup = json.loads(source.read_text())
                        if followup["scores"]["control"] != record["scores"]["control"]:
                            raise ValueError(f"{prefix} comparison differs from its control in {case}")
                        record["scores"].update(followup["scores"])
                        record.setdefault("followups", {})[prefix] = followup["configuration"]
                found[resolution, case] = record
    return found


def score_delta(record: dict, field: str, variant: str) -> tuple[float, float]:
    control = record["scores"]["control"]["indices"]
    changed = record["scores"][variant]["indices"]
    target = TARGETS[field]
    return (changed[target] - control[target], sum(changed[key] - control[key] for key in FIELDS[field]) / 15)


def choose_score(record: dict, methods: dict[str, str]) -> dict:
    control = record["scores"]["control"]["indices"]
    result = dict(control)
    for field, method in methods.items():
        variant = OPTIONS[field][method]
        selected = record["scores"][variant]["indices"]
        for name in FIELDS[field]:
            result[name] = selected[name]
    result["nNSE"] = mean(score for name, score in result.items() if name != "nNSE")
    followup = record.get("followups", {}).get("joint")
    if followup and followup["comparison"]["joint"] == methods:
        direct = record["scores"]["joint"]["indices"]
        if any(abs(direct[name] - score) > 1e-7 for name, score in result.items()):
            raise ValueError("Joint daily recalculation differs from its individual field comparisons")
        result = direct
    return {"before": control, "after": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", nargs="+", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    records = collect()
    if not records:
        print("Waiting for the first complete holdout.")
        return
    for field, methods in OPTIONS.items():
        for method, trial in methods.items():
            stats = {"/".join(key): score_delta(value, field, trial) for key, value in records.items()
                     if trial in value["scores"]}
            measured = {key: (round(target, 5), round(overall, 5)) for key, (target, overall) in stats.items()}
            if measured:
                print(field, method, measured)
    if args.selection:
        methods = dict(option.split("=", 1) for option in args.selection)
        needed = {OPTIONS[field][method] for field, method in methods.items()}
        prediction = {"/".join(key): choose_score(record, methods) for key, record in records.items()
                      if needed.issubset(record["scores"])}
        summary = {}
        for grid in CASES:
            comparisons = [value for case, value in prediction.items() if case.startswith(grid + "/")]
            if comparisons:
                means = {arm: {index: mean(entry[arm][index] for entry in comparisons)
                               for index in (*TARGETS.values(), "nNSE")} for arm in ("before", "after")}
                summary[grid] = means
        for key, pair in summary.items():
            print(key, {side: {index: round(score, 6) for index, score in value.items()}
                        for side, value in pair.items()})
        if args.out:
            expected = {f"{grid}/{case}" for grid, cases in CASES.items() for case in cases}
            if set(prediction) != expected:
                cli_error = ", ".join(sorted(expected - set(prediction)))
                raise ValueError(f"Some selected comparisons are still missing: {cli_error}")
            tests = {"/".join(key): record for key, record in records.items()}
            args.out.write_text(json.dumps({"calibrations": methods, "comparison": prediction,
                                            "summary": summary, "trials": tests}, indent=2) + "\n")


if __name__ == "__main__":
    main()
