"""Measure residual mean errors in the completely held-out lightweight scenarios."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from prepare_v3 import TRAIN_SCENARIOS
from climx_analog import CLIMX_INDEX_COLUMNS, LAT, LON, rnNSE, write_json
from run_v3 import files_to_dataset


HERE=Path(__file__).resolve().parent


def region_weights(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    mapped_lat=np.abs(lat[:,None]-np.asarray(LAT)).argmin(axis=0)
    mapped_lon=np.abs(lon[:,None]-np.asarray(LON)).argmin(axis=0)
    coarse=(mapped_lat[:,None]*len(lon)+mapped_lon).ravel()
    mask,native_lat=rnNSE._decode_mask()
    cell_weight=np.broadcast_to(np.cos(np.deg2rad(native_lat))[:,None],mask.shape).ravel()
    return np.stack([
        np.bincount(coarse,weights=cell_weight*(mask.ravel()==region),minlength=len(lat)*len(lon))
        for region in np.unique(mask[mask>=0])
    ])


def score(variance: np.ndarray, mse: np.ndarray, weights: np.ndarray) -> float:
    valid=variance>rnNSE._VAR_EPS_SQ
    ratio=mse[valid]/variance[valid]
    active=weights[:,valid]
    totals=active.sum(axis=1)
    present=totals>=1e-12
    scores=(active*((1-ratio)/(1+ratio))[None,:]).sum(axis=1)
    return float(np.mean(scores[present]/totals[present])) if present.any() else 0.


def measure(scenario: str) -> dict:
    with xr.open_dataset(HERE.parent/"improvement/lite-validation-16"/f"{scenario}_lite_truth_indices.nc") as raw:
        truth=raw[list(CLIMX_INDEX_COLUMNS)].load().fillna(0)
    prediction=files_to_dataset(HERE/f"lite-scale-{scenario}","gated64",3).fillna(0)
    weights=region_weights(truth.lat.values,truth.lon.values)
    results={}
    for name in CLIMX_INDEX_COLUMNS:
        obs=truth[name].transpose("time","lat","lon").values.reshape(truth.sizes["time"],-1).astype(np.float64)
        fit=prediction[name].transpose("time","lat","lon").values.reshape(truth.sizes["time"],-1).astype(np.float64)
        error=obs-fit
        spread=np.var(obs,axis=0)
        original=score(spread,np.square(error).mean(axis=0),weights)
        known_mean=score(spread,np.var(error,axis=0),weights)
        results[name]={"validation_nNSE":original,"zero_mean_error_diagnostic":known_mean,
                       "change":known_mean-original}
    return results


def main() -> None:
    analyses={scenario:measure(scenario) for scenario in TRAIN_SCENARIOS}
    write_json(HERE/"remaining-errors.json",{
        "scope":"Held-out lightweight ground truth used for attribution only",
        "holdouts":analyses,
    })
    for name, scores in analyses.items():
        ordered=sorted(scores,key=lambda index:scores[index]["change"],reverse=True)
        print(name,[(index,round(scores[index]["change"],4)) for index in ordered[:5]],flush=True)


if __name__=="__main__":
    main()
