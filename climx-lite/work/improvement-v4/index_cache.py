"""Reuse official calculations whose underlying daily fields are identical."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import xarray as xr

from prepare_thresholds import WORK
from climx_analog import CLIMX_INDEX_COLUMNS
from future_model import AnalogPlan, ClimateState


def validate_cache(path: Path, configuration: dict, state: ClimateState, plan: AnalogPlan) -> None:
    old = json.loads((path / "configuration.json").read_text())
    fields = ("release", "target", "resolution", "train", "forcing_only_training", "ancillary_training",
              "tile_size", "batch", "index_years", "latitude_indices", "longitude_indices", "smoke")
    if any(old[key] != configuration[key] for key in fields) or old["strategies"] != ["gated64"]:
        raise ValueError("The previous official calculations use different forecast inputs or coordinates")
    for name, digest in old["source_sha256"].items():
        source = WORK / "improvement-v3" / name
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"The previous daily forecast source for {name} has changed")
    with np.load(path / "emulator_parameters.npz") as saved:
        np.testing.assert_array_equal(saved["forecast_gmst_kelvin"], state.projected)
        np.testing.assert_array_equal(saved["gated64_kelvin"], plan.states)
        np.testing.assert_array_equal(saved["gated64_indices"], plan.assignments)
        expected = tuple((name, int(year)) for name, year in
                         zip(saved["gated64_scenarios"], saved["gated64_years"], strict=True))
        if expected != plan.entries:
            raise ValueError("The previous forecast used different daily analog years")
    rows = configuration["latitude_indices"]
    for first in rows[::configuration["tile_size"]]:
        if not (path / f"tile-{first:03d}-gated64.nc").is_file():
            raise FileNotFoundError(f"No previous calculation for latitude row {first}")


def complete_tile(changed: xr.Dataset, path: Path) -> xr.Dataset:
    retained = [name for name in CLIMX_INDEX_COLUMNS if name not in changed]
    with xr.open_dataset(path) as indexed:
        unchanged, checked = xr.align(indexed[retained].load(), changed, join="exact")
    return xr.merge([unchanged, checked], join="exact")[list(CLIMX_INDEX_COLUMNS)]


def validate_control(path: Path, configuration: dict, state: ClimateState, plan: AnalogPlan) -> None:
    scored = json.loads((path / "run.json").read_text())
    source = scored["configuration"]
    keys = ("release", "target", "resolution", "train", "forcing_only_training", "ancillary_training",
            "tile_size", "members", "batch", "index_years", "latitude_indices", "longitude_indices", "smoke")
    if any(source[key] != configuration[key] for key in keys) or "control" not in scored["scores"]:
        raise ValueError("The control benchmark uses different forecasts or validation cells")
    stable = ("improvement-v3/model_v3.py", "improvement-v2/future_model.py", "improvement/annual_partitions.py")
    if any(source["sources"][file] != configuration["sources"][file] for file in stable):
        raise ValueError("The control forecast code differs from this benchmark")
    with np.load(path / "emulator_parameters.npz") as saved:
        np.testing.assert_array_equal(saved["forecast_gmst_kelvin"], state.projected)
        np.testing.assert_array_equal(saved["donor_states"], plan.states)
        np.testing.assert_array_equal(saved["assignments"], plan.assignments)
        if tuple(zip(saved["donor_sources"], saved["donor_years"], strict=True)) != plan.entries:
            raise ValueError("The control benchmark used different analog years")
