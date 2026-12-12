"""Recalculate the matched threshold scores using the organizer's reference scorer."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from run_threshold_weather import (
    CLIMX_INDEX_COLUMNS, COLUMNS, CONTROL, MODES, PERIODS, TRAIN_SCENARIOS,
    baseline_paths, read, record, reference, tile_files, variants,
)
from climx_native import sampled_score as official_score
from threshold_archive import FIELDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    for field in FIELDS:
        parser.add_argument(f"--{field}", choices=MODES)
    args = parser.parse_args()
    selected = tuple((field, getattr(args, field)) for field in FIELDS if getattr(args, field))
    if not selected:
        parser.error("Select at least one measured version")
    model = next(name for name, group in variants(selected) if group == selected)
    previous = read(args.validation / "run.json")
    results = {}
    largest = 0.
    columns = {column for name, _ in selected for column in COLUMNS[name]}
    for case in TRAIN_SCENARIOS:
        config = previous["configuration"][case]
        coords = tuple(np.asarray(config[key]) for key in ("used_latitude_indices", "longitude_indices"))
        rows = config["tile_rows"]
        observed = tile_files(baseline_paths(case)[-1], "truth", rows)
        vintage = reference(case, rows)
        pieces = [tile_files(args.validation / case, f"{field}-{mode}", rows) for field, mode in selected]
        forecast = xr.merge([vintage.drop_vars(sorted(columns)), *pieces], join="exact")[list(CLIMX_INDEX_COLUMNS)]
        periods = {}
        for first, last in PERIODS:
            date = slice(f"{first}-01-01", f"{last}-01-01")
            tagged = f"{first}-{last}"
            expected = previous["folds"][case]["scores"][tagged]
            measured = {}
            for name, values in ((CONTROL, vintage), (model, forecast)):
                measured[name] = official_score(observed.sel(time=date), values.sel(time=date), *coords)
                largest = max(largest, max(abs(value - expected[name][column])
                                           for column, value in measured[name].items()))
            periods[tagged] = measured
            print(case, tagged, f"{measured[CONTROL]['nNSE']:.9f}", f"{measured[model]['nNSE']:.9f}", flush=True)
        results[case] = periods
    if largest > 1.e-8:
        raise ValueError(f"ClimX reference scorer differs by {largest}")
    record(args.out, {"folds": results, "selected": model, "max_absolute_score_difference": largest})


if __name__ == "__main__":
    main()
