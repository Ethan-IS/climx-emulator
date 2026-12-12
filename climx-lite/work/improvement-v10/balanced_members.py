"""Select a diverse set of actual weather years with balanced regional statistics."""
from __future__ import annotations

import numpy as np

from run_temperature import NATIVE_STAGE, rnNSE
from future_model import AnalogPlan
from native_inputs import SAMPLE_LAT, SAMPLE_LON
from prepare_v3 import DONOR_YEARS, YEARS
from prepare_v7 import CACHE
from rain_spells import ROLL_PEAK, ROLL_SQUARE, WET, WET_EXCESS, seasons
from climx_analog import SEED


def pools():
    mask, coordinates = rnNSE._decode_mask()
    selected = mask[SAMPLE_LAT[:, None], SAMPLE_LON].ravel()
    area = (np.cos(np.deg2rad(coordinates[SAMPLE_LAT]))[:, None] *
            np.ones((1, len(SAMPLE_LON)))).ravel()
    weights = np.stack([area * (selected == region) for region in np.unique(mask[mask >= 0])])
    return weights / weights.sum(axis=1, keepdims=True)


def training_features(training, available):
    weights = pools()
    selection = DONOR_YEARS[available] - YEARS[0]
    season = seasons(np.arange(12))
    observed = []
    for name in training:
        result = []
        rain = np.load(CACHE / name / "regional.npy", mmap_mode="r")[selection, :, :len(weights)]
        rain = rain[..., [WET, WET_EXCESS, ROLL_PEAK, ROLL_SQUARE]]
        result.append(np.log1p(np.maximum(rain, 0.)).reshape(len(selection), -1))
        for field in ("tasmin", "tasmax"):
            stock = np.load(NATIVE_STAGE / name / f"{field}_monthly.npy", mmap_mode="r")
            sampled = stock[selection[:, None, None, None], np.arange(12)[None, :, None, None],
                            SAMPLE_LAT[None, None, :, None], SAMPLE_LON[None, None, None, :], 0]
            values = np.einsum("tmx,rx->tmr", sampled.reshape(len(selection), 12, -1), weights, optimize=False)
            values = np.stack([values[:, season == period].mean(axis=1) for period in range(4)], axis=1)
            result.append(values.reshape(len(selection), -1))
        observed.append(np.concatenate(result, axis=1))
    return np.concatenate(observed).astype(np.float64)


def fit_plan(tile, statistics):
    strategy = tile.options[0]
    reference = tile.plans[strategy.name]
    availability = tile.state.training_years[DONOR_YEARS - YEARS[0]]
    identities = tuple((name, int(year)) for name in tile.training for year in DONOR_YEARS[availability])
    labels = np.array([tile.training.index(name) for name, _ in identities])
    dates = np.array([year for _, year in identities], dtype=np.float64)
    states = np.array([tile.state.training[case][year - YEARS[0]] for case, year in identities])
    exposure = np.stack([np.ones(len(states)), states - states.mean()], axis=1)
    slope = np.linalg.lstsq(exposure, statistics, rcond=None)[0]
    anomaly = statistics - np.einsum("ya,af->yf", exposure, slope, optimize=False)
    anomaly /= np.maximum(anomaly.std(axis=0, keepdims=True), .10)
    variance = anomaly.clip(-3.5, 3.5) ** 2 - 1.
    features = np.concatenate([anomaly.clip(-3.5, 3.5), .30 * variance], axis=1)
    features /= np.sqrt(features.shape[-1])
    dates = (dates - dates.mean()) / 26.
    warm = (states - states.mean()) / 1.3
    regime = np.column_stack([warm, .55 * warm ** 2, .5 * dates,
                              *[.32 * (labels == label) for label in np.unique(labels)]])
    design = np.concatenate([features, 1.3 * regime], axis=1)
    chosen = np.asarray([identities.index(entry) for entry in reference.entries], dtype=np.int64)
    # Average over donors with similar warming support to the original ensemble; preserve
    # the original forcing distribution, scenario balance, and temporal coverage.
    w = np.exp(-.5 * ((states[:, None] - states[chosen]) / .50) ** 2
               - .5 * ((dates[:, None] - dates[chosen]) / 1.05) ** 2)
    w /= w.sum(axis=0, keepdims=True)
    target = np.concatenate([np.sum(w.mean(axis=1, keepdims=True) * features, axis=0),
                             1.3 * regime[chosen].mean(axis=0)])
    cohort = design[chosen].mean(axis=0)
    gram = np.einsum("if,jf->ij", design, design, optimize=False)
    lengths = np.diag(gram)
    cardinality = len(chosen)
    before = float(np.square(cohort - target).sum())
    for _ in range(cardinality):
        distance = np.einsum("if,f->i", design, cohort - target, optimize=False)
        selected_design = lengths[chosen, None] + lengths[None, :] - 2. * gram[chosen, :]
        change = (2. * (distance[None, :] - distance[chosen, None]) / cardinality
                  + selected_design / cardinality ** 2)
        change[:, chosen] = np.inf
        old, new = np.unravel_index(np.argmin(change), change.shape)
        if change[old, new] >= -1.e-8:
            break
        cohort += (design[new] - design[chosen[old]]) / cardinality
        chosen[old] = new
    chosen.sort()
    random = np.random.default_rng(SEED)
    assignments = np.stack([random.permutation(cardinality) for _ in YEARS])
    plan = AnalogPlan(tuple(identities[index] for index in chosen), states[chosen], assignments)
    metadata = {
        "eligible_weather_years": len(identities),
        "selected_distinct_years": cardinality,
        "members_shared_with_v7": len(set(plan.entries).intersection(reference.entries)),
        "moment_error_before": before,
        "moment_error_after": float(np.square(cohort - target).sum()),
        "selected": [[case, year] for case, year in plan.entries],
    }
    return plan, metadata
