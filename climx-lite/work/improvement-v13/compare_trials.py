"""Compare the new daily emulators on full and complete-year ClimX holdouts."""
from __future__ import annotations

import numpy as np
import xarray as xr

from run_quantile import (
    HERE, LABEL as QUANTILE, OLD_TEMPERATURE, V11, V12, baseline, baseline_paths, read, record, tile_files,
)
from conserve_intensity import LABEL as CONSERVED
from run_temperature import rnNSE, sampled_score
from run_v11 import CLIMX_INDEX_COLUMNS, RAIN, THERMAL_COLUMNS, TRAIN_SCENARIOS
from spell_weather import LABEL as STATEFUL

METHODS = ("v11", "v12", QUANTILE, "temperature-transport", STATEFUL)


def checked_score(truth, estimate, geography, official):
    scores = sampled_score(truth, estimate, *geography)
    if official is not None:
        np.testing.assert_allclose([scores[key] for key in scores], [official[key] for key in scores],
                                   rtol=0., atol=1.e-8)
        scores = {key: official[key] for key in scores}
    scores["rain_average"] = float(np.mean([scores[name] for name in RAIN]))
    return scores


def rainfall_branch(old, rainfall):
    return xr.merge([old[list(THERMAL_COLUMNS)], rainfall[list(RAIN)]], join="exact")[list(CLIMX_INDEX_COLUMNS)]


def by_period(observed, models, config, official):
    geography = tuple(np.asarray(config[key]) for key in ("used_latitude_indices", "longitude_indices"))
    observed_years = observed.time.dt.year.values
    np.testing.assert_array_equal(observed_years, np.arange(2015, 2101))
    periods = {}
    for start, stop in ((2015, 2100), (2015, 2099), (2016, 2099), (2058, 2099)):
        calendar = dict(time=np.flatnonzero((observed_years >= start) & (observed_years <= stop)))
        full = (start, stop) == (2015, 2100)
        periods[f"{start}-{stop}"] = {
            name: checked_score(observed.isel(**calendar), estimate.isel(**calendar), geography,
                                official.get(name) if full else None)
            for name, estimate in models.items()
        }
    mask, _ = rnNSE._decode_mask()
    regions = mask[geography[0][:, None], geography[1]]
    return {"land_cells": int((regions >= 0).sum()), "regions": len(np.unique(regions[regions >= 0])),
            "scores": periods}


def main():
    quantiles = HERE / "quantile-holdouts"
    spells = HERE / "spell-validation"
    pilot = HERE / "conserved-intensity-pilot"
    archived = read(V12 / "paired-validation.json")
    reports = {"matched_grid": {}, "intensity_pilot": {}}
    for case in TRAIN_SCENARIOS:
        config = archived["configuration"][case]
        rows = config["tile_rows"]
        if case in config["train"] or config["members"] != 48:
            raise ValueError("The held-out scenario and ensemble size changed")
        archives = {name: read(folder / case / "configuration.json")
                    for name, folder in ((QUANTILE, quantiles), (STATEFUL, spells), (CONSERVED, pilot))}
        for name, candidate in archives.items():
            required = ("release", "train", "members", "latitude_indices", "longitude_indices")
            if any(candidate[key] != config[key] for key in required):
                raise ValueError(f"The {case} {name} comparison does not use the paired V12 setup")
            if name != CONSERVED:
                np.testing.assert_array_equal(candidate["used_latitude_indices"], config["used_latitude_indices"])
                if candidate["tile_rows"] != rows:
                    raise ValueError("The full-grid comparison has missing tiles")
        expected = tile_files(baseline_paths(case)[-1], "truth", rows)
        old = baseline(case, rows)
        reference = tile_files(V11 / f"validation-{case}", OLD_TEMPERATURE, rows)
        transported = tile_files(quantiles / case, QUANTILE, rows)
        stateful = tile_files(spells / case, STATEFUL, rows)
        models = dict(zip(METHODS, (reference, old, transported, rainfall_branch(transported, old),
                                   rainfall_branch(old, stateful)), strict=True))
        quantile_scores = read(quantiles / "run.json")["scores"][case]
        spell_scores = read(spells / "run.json")["scores"][case]
        official = {"v12": archived["scores"][case]["wet-season"],
                    QUANTILE: quantile_scores[QUANTILE], "temperature-transport": quantile_scores["new-temperature"],
                    STATEFUL: spell_scores[STATEFUL]}
        reports["matched_grid"][case] = by_period(expected, models, config, official)
        pilot_config = archives[CONSERVED]
        pilot_rows = pilot_config["tile_rows"]
        start = baseline(case, pilot_rows)
        alternative = tile_files(spells / case, STATEFUL, pilot_rows)
        refined = tile_files(pilot / case, CONSERVED, pilot_rows)
        compared = {"v12": start, STATEFUL: rainfall_branch(start, alternative),
                    CONSERVED: rainfall_branch(start, refined)}
        observed = tile_files(baseline_paths(case)[-1], "truth", pilot_rows)
        audit = read(pilot / "run.json")["scores"][case]
        reports["intensity_pilot"][case] = by_period(observed, compared, pilot_config, audit)
    summaries = {}
    for group, cases in reports.items():
        first = next(iter(cases.values()))["scores"]
        summaries[group] = {
            period: {name: {metric: float(np.mean([result["scores"][period][name][metric] for result in cases.values()]))
                            for metric in score}
                     for name, score in methods.items()}
            for period, methods in first.items()
        }
    result = {"scope": "Official regional nNSE on future holdouts, plus complete-year sensitivity",
              "members_per_scenario": 48, "last_year_days": 364, "folds": reports, "means": summaries}
    record(HERE / "comparison.json", result)
    for group, scores in summaries.items():
        print(group, {period: {name: round(points["nNSE"], 9) for name, points in methods.items()}
                      for period, methods in scores.items()}, flush=True)


if __name__ == "__main__":
    main()
