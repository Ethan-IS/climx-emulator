"""Attribute V10 errors on withheld native weather, without producing forecasts."""
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "improvement-v10"))
from run_temperature import CLIMX_INDEX_COLUMNS, RAIN, TRAIN_SCENARIOS, baseline_paths, read, rnNSE, tile_files, write_json

NAMES = ("baseline", "remove_mean_error", "remove_mean_and_trend_error", "remove_decadal_error")


def summarize(observed, predicted, lat, lon):
    mask, lat_coord = rnNSE._decode_mask()
    groups = mask[lat[:, None], lon].ravel()
    area = np.broadcast_to(np.cos(np.deg2rad(lat_coord[lat]))[:, None], (len(lat), len(lon))).ravel()
    registry = {}
    years = np.arange(len(observed.time), dtype=np.float64)
    temporal = years - years.mean()
    denominator = float(np.sum(temporal ** 2))
    for field in CLIMX_INDEX_COLUMNS:
        truth = observed[field].transpose("time", "lat", "lon").fillna(0).values.reshape(len(years), -1).astype(np.float64)
        fit = predicted[field].transpose("time", "lat", "lon").fillna(0).values.reshape(len(years), -1).astype(np.float64)
        variance = np.var(truth, axis=0)
        valid = (groups >= 0) & (variance > rnNSE._VAR_EPS_SQ)
        difference = truth[:, valid] - fit[:, valid]
        base = difference.mean(axis=0)
        centered = difference - base
        gradient = np.einsum("t,tc->c", temporal, centered, optimize=False) / denominator
        s = [
            np.mean(difference ** 2, axis=0),
            np.mean(centered ** 2, axis=0),
            np.mean((centered - temporal[:, None] * gradient) ** 2, axis=0),
            np.mean((difference - gaussian_filter1d(difference, 4.5, axis=0, mode="nearest")) ** 2, axis=0),
        ]
        group = groups[valid]
        mass = np.bincount(group, weights=area[valid], minlength=int(groups.max()) + 1)
        active = mass > 0.
        score = [
            float(np.mean(np.bincount(group, weights=area[valid] * (variance[valid] - error) /
                                     (variance[valid] + error), minlength=len(active))[active] / mass[active]))
            for error in s
        ]
        registry[field] = dict(zip(NAMES, score, strict=True))
    results = {
        label: {name: float(np.mean([registry[field][name] for field in fields])) for name in NAMES}
        for label, fields in (
            ("all", CLIMX_INDEX_COLUMNS),
            ("temperature", [name for name in CLIMX_INDEX_COLUMNS if name not in RAIN]),
            ("precipitation", RAIN),
        )
    }
    return {"by_index": registry, "scores": results}


results = {}
for case in TRAIN_SCENARIOS:
    _, _, truth = baseline_paths(case)
    output = HERE.parent / "improvement-v10" / f"region-confirm-{case}"
    con = read(output / "configuration.json")
    rows = con["tile_rows"]
    lat, lon = (np.asarray(con[coord]) for coord in ("used_latitude_indices", "longitude_indices"))
    results[case] = summarize(tile_files(truth, "truth", rows), tile_files(output, "initialized-region", rows), lat, lon)
    print(case, results[case]["scores"], flush=True)
average = {field: {name: float(np.mean([value["by_index"][field][name] for value in results.values()]))
                   for name in NAMES} for field in CLIMX_INDEX_COLUMNS}
print("Mean error-only uplift by index:",
      sorted(((field, round(value["remove_mean_error"] - value["baseline"], 6)) for field, value in average.items()),
             key=lambda pair: -pair[1]), flush=True)
write_json(HERE / "remaining-skill.json", {
    "scope": "Retrospective error attribution using held-out weather. The hypothetical offsets are never used for fitting or forecast delivery.",
    "results": results, "mean_index_scores": average,
})
