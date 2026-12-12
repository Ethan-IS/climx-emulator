"""Fit an initialization gate that remains invariant to the processing tile size."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix

from run_temperature import NATIVE_STAGE
from native_inputs import SAMPLE_LAT, SAMPLE_LON
from prepare_v7 import region_grid
from start_state import FIELDS, FOLD_IN, LEAD_DAYS, RAIN_UNITS


def fit_region_gate(training, input_directory):
    group, area = region_grid()
    sample_group = group[SAMPLE_LAT[:, None], SAMPLE_LON].ravel()
    sample_area = area[SAMPLE_LAT[:, None], SAMPLE_LON].ravel()
    population = np.bincount(sample_group, minlength=group.max() + 1)
    weight = sample_area / np.bincount(sample_group, weights=sample_area)[sample_group]
    region_count = population.size
    pool = csr_matrix((weight, (sample_group, np.arange(len(sample_group)))), shape=(region_count, len(sample_group)))
    cases = [np.load(input_directory / f"{name}-2015.npy", mmap_mode="r") for name in training]
    field_gates = []
    for i, field in enumerate(FIELDS):
        samples = [np.asarray(data[i][:, SAMPLE_LAT[:, None], SAMPLE_LON]) for data in cases]
        source_weather = np.stack(samples).reshape(len(training), LEAD_DAYS, -1)
        if field == "pr":
            source_weather = np.log1p(source_weather * RAIN_UNITS)
        population_sd = []
        for name in training:
            weather = np.load(NATIVE_STAGE / name / f"{field}_analog-by-latitude.npy", mmap_mode="r")
            data = np.stack([np.take(weather[row, FOLD_IN, :LEAD_DAYS], SAMPLE_LON, axis=2)
                             for row in SAMPLE_LAT], axis=2)
            if field == "pr":
                data = np.log1p(data * RAIN_UNITS)
            population_sd.append(data.reshape(len(FOLD_IN), LEAD_DAYS, -1))
        distribution = np.concatenate(population_sd)
        natural = np.var(distribution, axis=0, dtype=np.float64)
        estimated_disagreement = 2. * np.var(source_weather, axis=0, ddof=1, dtype=np.float64)
        numerator = gaussian_filter1d((pool @ estimated_disagreement.T), 3, axis=1, mode="nearest")
        denominator = gaussian_filter1d((pool @ natural.T), 3, axis=1, mode="nearest")
        global_disagreement = np.sum(estimated_disagreement * sample_area[None, :], axis=1) / sample_area.sum()
        global_variance = np.sum(natural * sample_area[None, :], axis=1) / sample_area.sum()
        local = population / (population + 16.)
        shared = .85 * local + .15
        shared[population == 0] = 0.
        numerator = shared[:, None] * numerator + (1. - shared[:, None]) * gaussian_filter1d(global_disagreement, 3)
        denominator = shared[:, None] * denominator + (1. - shared[:, None]) * gaussian_filter1d(global_variance, 3)
        confidence = np.maximum(0., 1. - numerator / np.maximum(2. * denominator, 1.e-7))
        taper = np.clip((LEAD_DAYS - 1 - np.arange(LEAD_DAYS)) / 15., 0., 1.)
        field_gates.append((np.minimum.accumulate(confidence, axis=1) * taper).astype(np.float32))
    return np.stack(field_gates)


def apply(baseline, first, bank, gates, selection, members):
    cases = tuple(bank)
    cardinality = len(baseline["tas"])
    realized = np.arange(first, first + cardinality)
    source = realized % len(cases)
    result = {field: array.copy() for field, array in baseline.items()}
    for i, field in enumerate(FIELDS):
        confidence = gates[i].T[:, selection]
        values = result[field][:, :LEAD_DAYS]
        observed = np.stack([bank[cases[n]][i] for n in source])
        if field == "pr":
            fraction = ((realized + .5) / members + .38196601125 * source) % 1.
            values[...] = np.where((fraction[:, None, None, None] < confidence[None, ...]), observed, values)
        else:
            values += confidence[None, ...] * (observed - values)
    np.minimum(result["tasmin"], result["tas"], out=result["tasmin"])
    np.maximum(result["tasmax"], result["tas"], out=result["tasmax"])
    return result
