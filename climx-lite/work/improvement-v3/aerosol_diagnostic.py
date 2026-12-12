"""Test whether public spatial aerosols add information to held-out monthly climate."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from prepare_v3 import LITE, LITE_STAGE, TRAIN_SCENARIOS
from climx_analog import LAT, official_file, rnNSE, write_json
from future_model import learn_gmst


FORCINGS=("BC_AX","BC_N","SO2","SO4_PR","OM_NI")
REGULARIZATION=.4


def emissions(scenario: str) -> np.ndarray:
    with xr.open_dataset(official_file(LITE,f"train_{scenario}")) as ds:
        months=ds[list(FORCINGS)].isel(forcing_scenario=0,drop=True).to_array("field").transpose(
            "time_month","lat","lon","field",
        )
        return months.values.reshape(86,12,12,18,len(FORCINGS))


def weather(scenario: str) -> np.ndarray:
    folder=LITE_STAGE/scenario
    rain=np.load(folder/"pr_monthly.npy")
    fields=[np.load(folder/f"{name}_monthly.npy")[...,0] for name in ("tas","tasmin","tasmax")]
    return np.stack([*fields,np.log(np.maximum(rain[...,0],0.)+.08),rain[...,6]],axis=-1)


def climate_regression(y: np.ndarray,x: np.ndarray,test: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    center=y.mean(axis=0)
    slope=np.einsum("y,y...->...",x,y,optimize=True)/(x @ x)
    grid=(None,)*(y.ndim-1)
    return center+slope*x[(slice(None),*grid)],center+slope*test[(slice(None),*grid)]


def score(truth: np.ndarray, forecast: np.ndarray, weights: np.ndarray) -> np.ndarray:
    mse=(np.square(truth-forecast).mean(axis=(0,1))*weights[...,None]).sum(axis=(0,1))
    return np.sqrt(mse/weights.sum())


def holdout(target: str, aerosols: dict[str,np.ndarray], outcomes: dict[str,np.ndarray], weights: np.ndarray) -> dict:
    train=tuple(name for name in TRAIN_SCENARIOS if name!=target)
    state=learn_gmst(train,target,native=LITE_STAGE,lite=LITE)
    signal=np.concatenate([state.training[name] for name in train])
    future=state.projected-signal.mean()
    signal=signal-signal.mean()
    gases=np.concatenate([aerosols[name] for name in train])
    floor=np.quantile(np.maximum(gases.reshape(-1,len(FORCINGS)),0.),.25,axis=0).clip(1e-22)
    train_gas=np.log1p(np.maximum(gases,0.)/floor)
    test_gas=np.log1p(np.maximum(aerosols[target],0.)/floor)
    correction_gas, forecast_gas=climate_regression(train_gas,signal,future)
    gas_residual=train_gas-correction_gas
    scale=gas_residual.std(axis=0).clip(.08)
    gas_residual=gas_residual/scale
    projected_gas=(test_gas-forecast_gas)/scale
    observed=np.concatenate([outcomes[name] for name in train])
    fit,base=climate_regression(observed,signal,future)
    cross=np.einsum("y...a,y...b->...ab",gas_residual,gas_residual,optimize=True)
    cross+=len(signal)*REGULARIZATION*np.eye(len(FORCINGS))
    rhs=np.einsum("y...a,y...b->...ab",gas_residual,observed-fit,optimize=True)
    slopes=np.linalg.solve(cross,rhs)
    offset=.5*np.einsum("y...a,...ab->y...b",projected_gas,slopes,optimize=True)
    caps=np.array([.5,.5,.5,.15,.035])
    candidate=base+offset.clip(-caps,caps)
    truth=outcomes[target]
    baseline,error=score(truth,base,weights),score(truth,candidate,weights)
    return {name:{"baseline_monthly_rmse":float(before),"with_aerosols_monthly_rmse":float(after),
                  "relative_change":float(after/before-1)}
            for name,before,after in zip(("tas","tasmin","tasmax","log_mean_pr","r10_probability"),
                                         baseline,error,strict=True)}


def main() -> None:
    aerosols={name:emissions(name) for name in TRAIN_SCENARIOS}
    outcomes={name:weather(name) for name in TRAIN_SCENARIOS}
    mask,_=rnNSE._decode_mask()
    area_weight=np.cos(np.deg2rad(np.asarray(LAT)))[:,None]
    weights=np.sum((mask>=0).reshape(12,16,18,16)*area_weight.reshape(12,16,1,1),axis=(1,3))
    results={name:holdout(name,aerosols,outcomes,weights) for name in TRAIN_SCENARIOS}
    path=Path(__file__).with_suffix(".json")
    write_json(path,{"metric":"monthly land-weighted RMSE","data":"official ClimX-lite only","holdouts":results})
    for case,fields in results.items():
        print(case, {k:round(v["relative_change"]*100,3) for k,v in fields.items()},flush=True)


if __name__=="__main__":
    main()
