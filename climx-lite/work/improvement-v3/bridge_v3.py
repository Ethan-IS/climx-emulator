"""Test a native forecast against a completely held-out public daily scenario on block means."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import logging
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from prepare_v3 import LITE, NATIVE_STAGE, WORK
from climx_analog import LAT, LON, CLIMX_INDEX_COLUMNS, TRAIN_SCENARIOS, calendar_layout, indices_xclim, official_file, rnNSE, score_indices, skill_summary, write_json
from climx_native import HISTORICAL_SUFFIX, SCORED_DAILY_VARIABLES
from annual_partitions import equivalent_annual_indices
from future_model import AnalogPlan, ClimateState, learn_gmst
from future_runner import DIMENSIONS, projected_calendar
from bridge_lite_holdout import BLOCK, grid_matches, native_positions
from model_v3 import STRATEGIES, Strategy, forecast_field, plan_members, train_tile


@dataclass(frozen=True)
class BridgeTile:
    row: int
    columns: np.ndarray
    training: tuple[str, ...]
    state: ClimateState
    plan: AnalogPlan
    strategy: Strategy


def predict(job: BridgeTile) -> tuple[int,np.ndarray,xr.Dataset]:
    indices_xclim._PERCENTILE_CACHE.clear()
    latitude = native_positions(np.array([job.row]))
    longitude = native_positions(job.columns)
    model = train_tile(NATIVE_STAGE,job.training,job.state,job.plan,job.strategy,latitude,longitude,include_ancillary=False)
    with xr.open_dataset(official_file(LITE,HISTORICAL_SUFFIX)) as raw:
        grid_matches(raw)
        hist = raw[["tasmin","tasmax","pr"]].isel(
            forcing_scenario=0,lat=[job.row],lon=job.columns,drop=True,
        ).sel(time=slice("1961","1990")).load()
    calendar = projected_calendar()
    years,days,months = calendar_layout(calendar)
    target = job.state.projected[years]
    total = None
    for start in range(0,job.strategy.members,2):
        chosen = job.plan.assignments[years,start:start+2].T
        temperatures = None
        coarsened = {}
        for name in SCORED_DAILY_VARIABLES:
            field = forecast_field(name,model,chosen,days,months,years,job.plan.states[chosen],target)
            if name=="tas":
                temperatures=field
            elif name=="tasmin":
                np.minimum(field,temperatures,out=field)
            elif name=="tasmax":
                np.maximum(field,temperatures,out=field)
                temperatures=None
            shape = (len(chosen),len(days),1,BLOCK,len(job.columns),BLOCK)
            coarsened[name] = (DIMENSIONS,field.reshape(shape).mean(axis=(3,5)))
            del field
        daily=xr.Dataset(coarsened,coords={"time":calendar.values,"lat":hist.lat,"lon":hist.lon})
        calculated=equivalent_annual_indices(daily,hist,group_years=85).fillna(0).astype(np.float64).sum("realization")
        total=calculated if total is None else total+calculated
    return job.row,job.columns,(total/job.strategy.members).astype(np.float32)


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",choices=TRAIN_SCENARIOS)
    p.add_argument("--train",nargs="+",choices=TRAIN_SCENARIOS,required=True)
    p.add_argument("--extra-forcing",nargs="+",choices=TRAIN_SCENARIOS,default=[])
    p.add_argument("--strategy",choices=STRATEGIES,required=True)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--block-columns",type=int,default=4)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.target in (*args.train,*args.extra_forcing) or set(args.train)&set(args.extra_forcing):
        p.error("Keep the evaluation scenario and each kind of training distinct")
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s")
    started=time.perf_counter()
    train=tuple(args.train)
    state=learn_gmst(train,args.target,native=NATIVE_STAGE,lite=LITE,lite_forcing_training=tuple(args.extra_forcing))
    strategy=STRATEGIES[args.strategy]
    plan=plan_members(state,train,strategy)
    with xr.open_dataset(WORK/"improvement/lite-validation-16"/f"{args.target}_lite_truth_indices.nc") as raw:
        truth=raw[list(CLIMX_INDEX_COLUMNS)].load().fillna(0)
    pred=xr.zeros_like(truth)
    mask,_=rnNSE._decode_mask()
    land=(mask>=0).reshape(12,BLOCK,18,BLOCK).any(axis=(1,3))
    jobs=[]
    for i, row in enumerate(land):
        cols=np.flatnonzero(row)
        for start in range(0,len(cols),args.block_columns):
            jobs.append(BridgeTile(i,cols[start:start+args.block_columns],train,state,plan,strategy))
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        for n, task in enumerate(as_completed(pool.submit(predict,j) for j in jobs),1):
            row,cols,result=task.result()
            for name in CLIMX_INDEX_COLUMNS:
                pred[name].values[:,row,cols]=result[name].transpose("time","lat","lon").values[:,0]
            if n%4==0 or n==len(jobs):
                logging.info("%s %s projected %d/%d block groups in %.1fs",
                             args.target,args.strategy,n,len(jobs),time.perf_counter()-started)
    scores=score_indices(truth,pred)
    pred.to_netcdf(args.out/"evaluation_indices.nc",engine="h5netcdf")
    write_json(args.out/"run.json",{
        "target":args.target,"train":list(train),"forcing_only_training":args.extra_forcing,
        "strategy":args.strategy,"members":strategy.members,"land_coarse_blocks":int(land.sum()),
        "scores":scores,"summary":skill_summary(scores),"elapsed_seconds":time.perf_counter()-started,
    })
    logging.info("%s %s %s",args.target,args.strategy,skill_summary(scores))


if __name__=="__main__":
    main()
