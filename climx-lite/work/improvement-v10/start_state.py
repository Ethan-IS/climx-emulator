"""Learn the useful lifetime of the shared 2015 climate simulation state."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d

from climx_analog import official_file
from climx_native import as_daily_hdf5
from native_inputs import DAYS_IN_MONTH
from prepare_v3 import DONOR_YEARS, NATIVE


FIELDS = ("tas", "tasmin", "tasmax", "pr")
LEAD_DAYS = 100
RAIN_UNITS = 86400.
FOLD_IN = np.flatnonzero((DONOR_YEARS >= 2017) & (DONOR_YEARS < 2040))


def weather_bank(tile, source_dir):
    rows, cols = tile.latitude_slots, tile.longitude_slots
    source_dir.mkdir(parents=True, exist_ok=True)
    data = {}
    normals = {}
    for case in tile.training:
        path = source_dir / f"{case}-2015.npy"
        if not path.is_file():
            raise FileNotFoundError(path)
        mapped = np.load(path, mmap_mode="r")
        data[case] = mapped[:, :, rows[:, None], cols]
        for index, field in enumerate(FIELDS):
            root = tile.root / case / f"{field}_analog-by-latitude.npy"
            daily = np.load(root, mmap_mode="r")
            normals[case, field] = np.take(daily[rows][:, FOLD_IN, :LEAD_DAYS], cols, axis=3).transpose(1, 2, 0, 3)
            if index == 3:
                normals[case, field] = np.log1p(normals[case, field] * RAIN_UNITS)
    return data, normals


def stage_source(case, output):
    output.mkdir(parents=True, exist_ok=True)
    source = official_file(NATIVE, f"train_{case}")
    path = output / f"{case}-2015.npy"
    with h5py.File(source) as raw:
        weather = np.stack([as_daily_hdf5(raw, field)[0, :LEAD_DAYS] for field in FIELDS])
    if not np.isfinite(weather).all() or np.min(weather[-1]) < 0.:
        raise ValueError("Non-finite initial-state weather in the training scenario")
    pending = path.with_suffix(".part.npy")
    np.save(pending, weather, allow_pickle=False)
    pending.replace(path)


def fit_gate(data, normals, fields):
    names = tuple(data)
    pairs = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]
    rates = {}
    for i, field in enumerate(fields):
        initialized = np.stack([data[name][i] for name in names])
        if field == "pr":
            initialized = np.log1p(initialized * RAIN_UNITS)
        calibration = np.concatenate([normals[name, field] for name in names])
        variation = np.var(calibration, axis=0, dtype=np.float64).mean(axis=(1, 2))
        spread = np.stack([np.mean((initialized[a] - initialized[b]) ** 2, axis=(1, 2))
                           for a, b in pairs]).mean(axis=0)
        variation = gaussian_filter1d(variation, 3., mode="nearest")
        spread = gaussian_filter1d(spread, 3., mode="nearest")
        # Training pathways share the initial state. As their disagreement approaches
        # two independent weather draws, let the main emulator take over.
        ratio = spread / np.maximum(2. * variation, 1.e-6)
        reliable = np.minimum.accumulate(np.clip(1. - ratio, 0., 1.))
        lead = np.arange(LEAD_DAYS)
        taper = np.clip((LEAD_DAYS - 1 - lead) / 15., 0., 1.)
        rates[field] = (reliable * taper).astype(np.float32)
    return rates


def initialize(fields, first, bank, gate, members):
    cases = tuple(bank)
    selected = np.arange(first, first + len(fields["tas"])) % len(cases)
    altered = {field: values.copy() for field, values in fields.items()}
    for index, (field, values) in enumerate(altered.items()):
        observed = np.stack([bank[cases[case]][FIELDS.index(field)] for case in selected])
        if field == "pr":
            # Retain observed storm depths and the transitions within each climate realization.
            # The switch date changes across members rather than averaging out wet days.
            fraction = (np.arange(first, first + len(values)) + .5) / members
            fraction = (fraction + .38196601125 * selected) % 1.
            use = fraction[:, None] < gate[field]
            values[:, :LEAD_DAYS] = np.where(use[..., None, None], observed, values[:, :LEAD_DAYS])
        else:
            w = gate[field][None, :, None, None]
            tomorrow = values[:, :LEAD_DAYS]
            tomorrow += w * (observed - tomorrow)
    np.minimum(altered["tasmin"], altered["tas"], out=altered["tasmin"])
    np.maximum(altered["tasmax"], altered["tas"], out=altered["tasmax"])
    return altered
