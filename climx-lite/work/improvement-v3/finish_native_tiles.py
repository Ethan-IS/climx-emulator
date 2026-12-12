"""Use spare CPU cores to compute the end of a running native projection."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from prepare_v3 import NATIVE_STAGE, LITE
from future_model import learn_gmst
from model_v3 import STRATEGIES, plan_members
from run_v3 import WorkTile, grid, run_tile


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    ap.add_argument("--tail",type=int,default=24)
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    config=json.loads((args.run/"configuration.json").read_text())
    for name, expected in config["source_sha256"].items():
        source=Path(__file__).with_name(name)
        if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"The active projection was launched using a different {name}")
    target=config["target"]
    train=tuple(config["train"])
    auxiliary=tuple(config["ancillary_training"])
    strategies=tuple(STRATEGIES[s] for s in config["strategies"])
    if target!="ssp245" or len(strategies)!=1:
        raise ValueError("This helper expects the active native main-track run")
    strategy=strategies[0]
    state=learn_gmst(train,target,native=NATIVE_STAGE,lite=LITE,
                     lite_forcing_training=tuple(config["forcing_only_training"]))
    plan=plan_members(state,train,strategy)
    with np.load(args.run/"emulator_parameters.npz") as parameters:
        np.testing.assert_array_equal(state.projected,parameters["forecast_gmst_kelvin"])
        np.testing.assert_array_equal(plan.assignments,parameters[f"{strategy.name}_indices"])
        np.testing.assert_array_equal(plan.states,parameters[f"{strategy.name}_kelvin"])
    lat,lon,first,last=grid(NATIVE_STAGE,train[0],True,False)
    size=config["tile_size"]
    helper=args.run/"tail-worker"
    helper.mkdir(exist_ok=True)
    ranges=list(range(0,len(lat),size))[-args.tail:][::-1]
    jobs=[]
    for start in ranges:
        path=args.run/f"tile-{start:03d}-{strategy.name}.nc"
        if path.is_file():
            continue
        take=slice(start,start+size)
        tile=WorkTile(NATIVE_STAGE,helper,first[take],last,lat[take],lon,target,train,auxiliary,
                      strategies,state,{strategy.name:plan},start,config["batch"],True,False,
                      config["index_years"])
        jobs.append((tile,path))
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        queue={pool.submit(run_tile,tile):final for tile,final in jobs}
        for count,task in enumerate(as_completed(queue),1):
            task.result()
            final=queue[task]
            try:
                final.hardlink_to(helper/final.name)
            except FileExistsError:
                pass
            print(count,len(jobs),final.name,round(time.monotonic()-started,1),flush=True)


if __name__=="__main__":
    main()
