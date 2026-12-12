"""Report sensitivity of held-out score changes to geography and evaluation years."""
from pathlib import Path
import sys

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from v18_reference import (
    ARCHIVE, CLIMX_INDEX_COLUMNS, RAIN, TRAIN_SCENARIOS, baseline_paths, control, geography,
    read, record, sampled_score, tile_files,
)
from run_temperature import rnNSE

ROOT = HERE.parent / "joint-support-validation"


def regional_change(actual, original, candidate, lat, lon):
    zones, base_lat = rnNSE._decode_mask()
    area = np.broadcast_to(np.cos(np.deg2rad(base_lat[lat]))[:, None], (len(lat), len(lon))).ravel()
    classes = zones[lat[:, None], lon].ravel()
    ids = np.unique(classes[classes >= 0])
    changes = np.full((len(CLIMX_INDEX_COLUMNS), len(ids)), np.nan)
    for j, field in enumerate(CLIMX_INDEX_COLUMNS):
        def array(ds):
            return ds[field].transpose("time", "lat", "lon").fillna(0).values.reshape(len(actual.time), -1).astype(np.float64)

        truth = array(actual)
        var = np.var(truth, axis=0)
        valid = (classes >= 0) & (var > rnNSE._VAR_EPS_SQ)
        def cell_score(pred):
            mse = np.square(array(pred)[:, valid] - truth[:, valid]).mean(axis=0)
            return (var[valid] - mse) / (var[valid] + mse)

        delta = cell_score(candidate) - cell_score(original)
        for column, region in enumerate(ids):
            belongs = classes[valid] == region
            if np.any(belongs):
                changes[j, column] = np.average(delta[belongs], weights=area[valid][belongs])

    paired = np.nanmean(changes, axis=1).mean()
    official = sampled_score(actual, candidate, lat, lon)["nNSE"] - sampled_score(actual, original, lat, lon)["nNSE"]
    np.testing.assert_allclose(paired, official, atol=1.e-10, rtol=0.)
    omitted = np.array([np.nanmean(np.delete(changes, i, axis=1), axis=1).mean() for i in range(len(ids))])
    weighted = np.nansum(changes / np.isfinite(changes).sum(axis=1, keepdims=True), axis=0) / len(changes)
    return {
        "score_change": float(paired), "positive_contributions": int(np.sum(weighted > 0)), "regions": len(ids),
        "omit_one_range": [float(omitted.min()), float(omitted.max())],
        "largest_region_contribution": float(weighted.max()), "largest_region": int(ids[weighted.argmax()]),
    }


def main():
    experiment = read(ROOT / "run.json")
    saved = read(HERE.parents[3] / "outputs" / "ClimX-V18" / "V18-paired-validation.json")
    report = {}
    for case in TRAIN_SCENARIOS:
        parameters = read(ARCHIVE / "run.json")["configuration"][case]
        lat, lon, mask, _, regions = geography(parameters)
        rows = parameters["tile_rows"]
        assert mask.sum() == 1746 and regions == 46
        before = control(case, rows)
        truth = tile_files(baseline_paths(case)[-1], "truth", rows)
        after = xr.merge((before[list(RAIN)], tile_files(ROOT / case,"coherent-temperature",rows)),join="exact")
        results = {}
        for start, stop in ((2015,2100),(2015,2099),(2015,2057),(2058,2099)):
            key = f"{start}-{stop}"
            dates = slice(f"{start}-01-01", f"{stop}-01-01")
            out = regional_change(*(ds.sel(time=dates) for ds in (truth,before,after)),lat,lon)
            scores = experiment["folds"][case]["scores"][key]
            ref = scores["coherent-temperature"]["nNSE"] - scores["v17"]["nNSE"]
            np.testing.assert_allclose(ref, out["score_change"], atol=1e-8,rtol=0)
            results[key] = out
            if case=="ssp370" or stop==2100:
                print(case,key,out,flush=True)
        report[case] = results
    support = saved["selected"]["thermal"]["support_by_holdout"]
    for threshold in [0,.50,.65,.80,.90,.95,1.]:
        aggregate = {period:sum(report[case][period]["score_change"] if support[case]>=threshold else 0.
                                for case in report) / len(report) for period in ("2015-2100","2015-2099")}
        print("threshold",threshold,aggregate,flush=True)
    record(HERE/"geography.json",report)


if __name__=="__main__":
    main()
