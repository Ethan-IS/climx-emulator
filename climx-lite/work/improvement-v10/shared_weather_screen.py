"""Measure shared variability in the organizer's three native training runs."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from tempfile import TemporaryDirectory
from pathlib import Path

from run_temperature import HERE, LITE, NATIVE_STAGE, TRAIN_SCENARIOS, rnNSE, write_json
from future_model import learn_gmst
from native_inputs import SAMPLE_LAT, SAMPLE_LON

FIELDS = ("tas", "tasmin", "tasmax", "pr")
PHASES = {"first_year": (0, 1), "years_2_to_5": (1, 5), "years_6_to_20": (5, 20),
          "years_21_to_86": (20, 86), "all_years": (0, 86)}


def data():
    return {
        case: {
            field: np.load(NATIVE_STAGE / case / f"{field}_monthly.npy", mmap_mode="r")[..., 0][
                :, :, SAMPLE_LAT[:, None], SAMPLE_LON]
            for field in FIELDS
        }
        for case in TRAIN_SCENARIOS
    }


def compare():
    matrix = data()
    for path in matrix.values():
        path["pr"] = np.log1p(path["pr"])
    mask, coordinates = rnNSE._decode_mask()
    mask = mask[SAMPLE_LAT[:, None], SAMPLE_LON]
    weights = np.cos(np.deg2rad(coordinates[SAMPLE_LAT]))[:, None] * (mask >= 0)
    for region in np.unique(mask[mask >= 0]):
        some = mask == region
        weights[some] /= weights[some].sum()
    weights /= weights.sum()
    results = {}
    for target in TRAIN_SCENARIOS:
        train = tuple(case for case in TRAIN_SCENARIOS if case != target)
        with TemporaryDirectory(prefix="climx-v10-shared-") as temporary:
            fit = Path(temporary)
            for name in ("native-historical-gmst.npz", *train):
                (fit / name).symlink_to(NATIVE_STAGE / name)
            state = learn_gmst(train, target, native=fit, lite=LITE)
        source = np.concatenate([state.training[case] for case in train])
        center = source.mean()
        centered = source - center
        out = {}
        for field in FIELDS:
            raw = np.concatenate([matrix[case][field] for case in train])
            position = raw.mean(axis=0)
            trend = np.einsum("t,tmij->mij", centered, raw, optimize=False) / (centered @ centered + .20 ** 2 * len(centered))
            signal = {case: matrix[case][field] - position - (state.training[case] - center)[:, None, None, None] * trend
                      for case in train}
            baseline = position + (state.projected - center)[:, None, None, None] * trend
            residual = matrix[target][field] - baseline
            average = np.mean(list(signal.values()), axis=0)
            # Calibrate only on the two permitted branches. Correlation reliance is reduced
            # with longer forecast leads, where the same simulation state is less informative.
            left, right = signal.values()
            report = {}
            for label, (first, stop) in PHASES.items():
                segment = slice(first, stop)
                a, b = left[segment], right[segment]
                delta = residual[segment]
                concordance = np.sum(weights * np.mean(a * b, axis=(0, 1)))
                spread = np.sum(weights * np.mean((a ** 2 + b ** 2) / 2., axis=(0, 1)))
                confidence = np.clip(2. * concordance / (spread + concordance), 0., .80)
                corrections = {
                    "same_calendar_month": average[segment] * confidence,
                    "fixed_half_strength": average[segment] * .5,
                    "decadal": gaussian_filter1d(average, 4., axis=0, mode="nearest")[segment] * .65,
                }
                base = float(np.sqrt(np.sum(weights * np.mean(delta ** 2, axis=(0, 1)))))
                report[label] = {
                    "baseline_rmse": base, "training_pair_correlation": float(concordance / spread),
                    **{name: float(np.sqrt(np.sum(weights * np.mean((delta - adjustment) ** 2, axis=(0, 1)))))
                       for name, adjustment in corrections.items()},
                }
            out[field] = report
        results[target] = out
    write_json(HERE / "shared-weather-screen.json", results)
    for case, fields in results.items():
        print(case)
        for name in ("tasmin", "tasmax", "pr"):
            results_by_phase = fields[name]
            print(name, [(phase, round(s["training_pair_correlation"], 3),
                          round(100 * (s["same_calendar_month"] / s["baseline_rmse"] - 1.), 2))
                         for phase, s in results_by_phase.items()])


if __name__ == "__main__":
    compare()
