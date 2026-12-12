"""Report paired additions to the V5 climate emulator."""
from collections import defaultdict
import json

import numpy as np

from thermal_balance import HERE, V5, V5_CHOICE, write_json


def main() -> None:
    published = json.loads((V5 / "paired-validation-final.json").read_text())
    per_fold = {}
    by_resolution = defaultdict(list)
    for scope, original in published["folds"].items():
        grid, case = scope.split("/")
        folder = f"trial-{grid}-{case}"
        complete = json.loads((HERE / folder / "run.json").read_text())
        events = json.loads((HERE / f"events-{folder}" / "run.json").read_text())
        nights = json.loads((HERE / f"night-{folder}" / "run.json").read_text())
        control = original["scores"][V5_CHOICE]["indices"]
        for run in (complete, events, nights):
            for index, expected in control.items():
                np.testing.assert_allclose(run["scores"]["v5-replay"]["indices"][index], expected, atol=1e-12, rtol=0.)
            for field in ("latitude_indices", "longitude_indices", "members", "batch", "train", "forcing_only_training"):
                if run["configuration"][field] != original["configuration"][field]:
                    raise ValueError(f"The experiment changed {scope} {field}")
        scores = {"v5": control, **{name: complete["scores"][name]["indices"]
                                    for name in ("shared-mean", "diurnal-center")},
                  "event-frequency": events["scores"]["event-frequency"]["indices"],
                  "night-center": nights["scores"]["night-center"]["indices"]}
        per_fold[scope] = scores
        by_resolution[grid].append(scores)
    averages = {
        grid: {
            name: {index: float(np.mean([fold[name][index] for fold in folds])) for index in folds[0][name]}
            for name in folds[0]
        }
        for grid, folds in by_resolution.items()
    }
    for grid, candidates in averages.items():
        base = candidates["v5"]["nNSE"]
        for name, scores in candidates.items():
            print(f"{grid:<6} {name:<18} {scores['nNSE']:.8f} ({scores['nNSE'] - base:+.8f})", flush=True)
    write_json(HERE / "thermal-trial-comparison.json", {"folds": per_fold, "means": averages})


if __name__ == "__main__":
    main()
