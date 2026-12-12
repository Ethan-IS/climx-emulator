"""Run held-out ClimX benchmarks or reproduce a full-resolution daily-ensemble submission."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import logging
import multiprocessing
from pathlib import Path
import time

import numpy as np
import xarray as xr

from prepare_v3 import LITE, LITE_STAGE, NATIVE, NATIVE_STAGE, WORK, YEARS
from native_inputs import SAMPLE_LAT, SAMPLE_LON
from climx_analog import (
    CLIMX_INDEX_COLUMNS, LAT, LON, RELEASE, TRAIN_SCENARIOS, TEST_SCENARIO, VARIABLES,
    calendar_layout, indices_xclim, official_file, rnNSE, score_indices, skill_summary, write_json,
    write_kaggle_submission_parquet,
)
from climx_native import (
    DEFAULT_CACHE, HISTORICAL_SUFFIX, SCORED_DAILY_VARIABLES, Tile, make_history_tile, sampled_score,
    write_native_reference,
)
from future_model import AnalogPlan, ClimateState, learn_gmst
from future_runner import DIMENSIONS, projected_calendar, write_indices
from annual_partitions import equivalent_annual_indices
from verify_parquet import check as verify_parquet
from model_v3 import STRATEGIES, Strategy, ancillary_sources, forecast_field, plan_members, train_tile


@dataclass(frozen=True)
class WorkTile:
    root: Path
    output: Path
    latitude_slots: np.ndarray
    longitude_slots: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    target: str
    training: tuple[str, ...]
    ancillary_training: tuple[str, ...]
    options: tuple[Strategy, ...]
    state: ClimateState
    plans: dict[str, AnalogPlan]
    first_row: int
    batch: int
    native: bool
    validation: bool
    index_years: int = 20


def history_for(tile: WorkTile) -> xr.Dataset:
    if tile.native:
        manifest = json.loads((DEFAULT_CACHE / "reference.json").read_text())
        native_tile = Tile(DEFAULT_CACHE, tile.output, tile.output, tile.target, tuple(tile.latitude_slots),
                           tuple(tile.longitude_slots), tile.first_row, False, tile.batch, .65)
        return make_history_tile(native_tile, tile.latitude, tile.longitude, manifest["reference_time_size"])
    with xr.open_dataset(official_file(LITE, HISTORICAL_SUFFIX)) as raw:
        return raw[["tasmin","tasmax","pr"]].isel(
            forcing_scenario=0, lat=tile.latitude_slots, lon=tile.longitude_slots, drop=True,
        ).sel(time=slice("1961","1990")).load()


def predict_indices(tile: WorkTile, history: xr.Dataset, strategy: Strategy, calendar: xr.DataArray) -> tuple[xr.Dataset,float]:
    years, days, months = calendar_layout(calendar)
    plan = tile.plans[strategy.name]
    model = train_tile(tile.root, tile.training, tile.state, plan, strategy, tile.latitude_slots, tile.longitude_slots,
                       ancillary_training=tile.ancillary_training,include_ancillary=not tile.validation)
    target = tile.state.projected[years]
    variables = {}
    maximum_rain = 0.
    dims = {"time":calendar.values, "lat":tile.latitude, "lon":tile.longitude}
    for start in range(0,strategy.members,tile.batch):
        select = plan.assignments[years, start:start+tile.batch].T
        states = plan.states[select]
        names = SCORED_DAILY_VARIABLES if tile.validation else VARIABLES
        for name in names:
            forecast = forecast_field(name, model, select, days, months, years, states, target)
            if not np.isfinite(forecast).all():
                raise ValueError(f"{name} has non-finite weather at native row {tile.first_row}")
            if name in SCORED_DAILY_VARIABLES:
                variables[name] = (DIMENSIONS,forecast)
        np.minimum(variables["tasmin"][1],variables["tas"][1],out=variables["tasmin"][1])
        np.maximum(variables["tasmax"][1],variables["tas"][1],out=variables["tasmax"][1])
        maximum_rain = max(maximum_rain,float(variables["pr"][1].max()) * 86400.)
        daily = xr.Dataset(variables,coords=dims)
        indices = equivalent_annual_indices(daily,history,group_years=tile.index_years)
        subtotal = indices.fillna(0).astype(np.float64).sum(dim="realization")
        total = subtotal if start == 0 else total + subtotal
        variables.clear()
        del forecast, daily
    return (total/strategy.members).astype(np.float32), maximum_rain


def official_native_truth(tile: WorkTile, history: xr.Dataset, calendar: xr.DataArray) -> xr.Dataset:
    first, end = tile.first_row,tile.first_row+len(tile.latitude)
    raw = {}
    for name in SCORED_DAILY_VARIABLES:
        values = np.load(tile.root/tile.target/f"{name}_truth.npy",mmap_mode="r")
        raw[name] = (DIMENSIONS,values[None,:,first:end])
    daily = xr.Dataset(raw,coords={"time":calendar.values,"lat":tile.latitude,"lon":tile.longitude})
    return equivalent_annual_indices(daily,history,group_years=tile.index_years).squeeze("realization",drop=True)


def run_tile(tile: WorkTile) -> dict:
    started = time.perf_counter()
    stem = f"tile-{tile.first_row:03d}"
    indices_xclim._PERCENTILE_CACHE.clear()
    history = history_for(tile)
    calendar = projected_calendar()
    log, peaks = {}, {}
    for strategy in tile.options:
        dest = tile.output/f"{stem}-{strategy.name}.nc"
        elapsed = time.perf_counter()
        if not dest.exists():
            forecast, rainfall = predict_indices(tile, history, strategy, calendar)
            write_indices(forecast,dest)
            peaks[strategy.name] = rainfall
            del forecast
        log[strategy.name] = time.perf_counter() - elapsed
    if tile.native and tile.validation:
        dest = tile.output/f"{stem}-truth.nc"
        if not dest.exists():
            write_indices(official_native_truth(tile, history, calendar),dest)
    return {"latitude_row":tile.first_row,"seconds":time.perf_counter()-started,"strategies":log,"max_rain_mm":peaks}


def files_to_dataset(output: Path, kind: str, tiles: int) -> xr.Dataset:
    names = sorted(output.glob(f"tile-*-{kind}.nc"))
    if len(names) != tiles:
        raise ValueError(f"Expected {tiles} completed tiles for {kind}, found {len(names)}")
    buffers = []
    for path in names:
        with xr.open_dataset(path) as result:
            buffers.append(result.load())
    grid = xr.concat(buffers,dim="lat")
    np.testing.assert_array_equal(grid.time.dt.year.values, YEARS)
    return grid


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resolution",choices=("lite","native"))
    parser.add_argument("target",choices=(*TRAIN_SCENARIOS,TEST_SCENARIO))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--strategies",nargs="+",choices=STRATEGIES,required=True)
    parser.add_argument("--train",nargs="+",choices=TRAIN_SCENARIOS)
    parser.add_argument("--extra-forcing",nargs="+",choices=TRAIN_SCENARIOS,default=[])
    parser.add_argument("--ancillary-train",nargs="+",choices=TRAIN_SCENARIOS)
    parser.add_argument("--tile",type=int)
    parser.add_argument("--batch",type=int,default=2)
    parser.add_argument("--index-years",type=int,default=20)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    args.train = tuple(args.train or (name for name in TRAIN_SCENARIOS if name != args.target))
    if set(args.train) & (set(args.extra_forcing)|{args.target}) or args.target in args.extra_forcing:
        parser.error("Hold out the complete target scenario from both kinds of training")
    if args.ancillary_train and not set(args.ancillary_train).issubset(args.train):
        parser.error("Auxiliary sources must be part of training")
    if args.target == TEST_SCENARIO and (args.resolution != "native" or len(args.strategies) != 1):
        parser.error("Export a native run with exactly one validated strategy")
    if min(args.batch, args.workers, args.index_years) < 1 or (args.tile is not None and args.tile < 1):
        parser.error("Use positive tile, batch, and worker sizes")
    return args


def main() -> None:
    started = time.perf_counter()
    args = arguments()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s")
    native = args.resolution == "native"
    validation = args.target != TEST_SCENARIO
    root = NATIVE_STAGE if native else LITE_STAGE
    lat, lon, lat_slots, lon_slots = grid(root, args.train[0], native, validation)
    tile_size = args.tile or (6 if native and validation else 4 if native else 6)
    if args.smoke:
        tile_size=2
        lat,lon,lat_slots,lon_slots = lat[:2],lon[:4],lat_slots[:2],lon_slots[:4]
    if native:
        write_native_reference(official_file(NATIVE, HISTORICAL_SUFFIX),DEFAULT_CACHE,12)
    state = learn_gmst(args.train,args.target,native=root,lite=LITE,lite_forcing_training=tuple(args.extra_forcing))
    auxiliary=tuple(args.ancillary_train) if args.ancillary_train else ancillary_sources(root,args.train)
    strategies = tuple(STRATEGIES[name] for name in args.strategies)
    plans = {s.name:plan_members(state,args.train,s) for s in strategies}
    args.output.mkdir(parents=True,exist_ok=True)
    manifest = {
        "release":RELEASE,"target":args.target,"resolution":args.resolution,"train":list(args.train),
        "forcing_only_training":args.extra_forcing,"ancillary_training":list(auxiliary),
        "strategies":args.strategies,"tile_size":tile_size,
        "batch":args.batch,"index_years":args.index_years,
        "latitude_indices":lat_slots.tolist(),"longitude_indices":lon_slots.tolist(),
        "smoke":args.smoke,"source_sha256":{
            name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("run_v3.py","model_v3.py","prepare_v3.py")
        },
    }
    marker = args.output/"configuration.json"
    if marker.is_file() and json.loads(marker.read_text()) != manifest:
        raise ValueError("Existing tile parameters differ from the requested run")
    write_json(marker,manifest)
    parameters = {"forecast_gmst_kelvin":state.projected, **state.corrections}
    if state.holdout_observed is not None:
        parameters["holdout_gmst_kelvin_for_validation"] = state.holdout_observed
    for label, plan in plans.items():
        parameters[f"{label}_indices"] = plan.assignments
        parameters[f"{label}_kelvin"] = plan.states
        parameters[f"{label}_scenarios"] = [name for name,_ in plan.entries]
        parameters[f"{label}_years"] = [year for _,year in plan.entries]
    np.savez_compressed(args.output/"emulator_parameters.npz",**parameters)
    jobs = [WorkTile(root,args.output,lat_slots[start:start+tile_size],lon_slots,lat[start:start+tile_size],lon,
                     args.target,args.train,auxiliary,strategies,state,plans,start,args.batch,native,
                     validation and not args.smoke,args.index_years)
            for start in range(0,len(lat),tile_size)]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        active = [pool.submit(run_tile,job) for job in jobs]
        for i, done in enumerate(as_completed(active),1):
            result=done.result()
            if i%4 == 0 or i==len(jobs):
                logging.info("%s %d/%d tiles, %.1fs elapsed, tile %s",args.target,i,len(jobs),
                             time.perf_counter()-started,result)
    if args.smoke:
        return
    record = record_results(args, validation, native, len(jobs), lat_slots, lon_slots)
    record["configuration"]=manifest
    record["elapsed_seconds"]=time.perf_counter()-started
    write_json(args.output/"run.json",record)


def grid(root:Path, scenario:str, native:bool, validation:bool) -> tuple[np.ndarray,...]:
    coords = json.loads((root/scenario/"manifest.json").read_text())
    lat,lon = np.asarray(coords["latitude"]),np.asarray(coords["longitude"])
    if native and validation:
        return lat[SAMPLE_LAT],lon[SAMPLE_LON],SAMPLE_LAT,SAMPLE_LON
    return lat,lon,np.arange(len(lat)),np.arange(len(lon))


def record_results(args:argparse.Namespace, validation:bool, native:bool,
                   tiles:int, lat_slots:np.ndarray, lon_slots:np.ndarray) -> dict:
    result = {}
    scores = {}
    if validation and native:
        truth = files_to_dataset(args.output,"truth",tiles)
        region_mask,_ = rnNSE._decode_mask()
        sample = region_mask[lat_slots[:,None],lon_slots]
        result["sample_land_cells"] = int(np.count_nonzero(sample >= 0))
        result["sample_land_regions"] = int(len(np.unique(sample[sample >= 0])))
    elif validation:
        path = WORK/"improvement/lite-validation-16"/f"{args.target}_lite_truth_indices.nc"
        with xr.open_dataset(path) as reference:
            truth = reference[list(CLIMX_INDEX_COLUMNS)].load().fillna(0)
    for name in args.strategies:
        model = files_to_dataset(args.output,name,tiles)
        if validation:
            values = sampled_score(truth,model,lat_slots,lon_slots) if native else score_indices(truth,model)
            scores[name] = {"indices":values,"summary":skill_summary(values)}
            logging.info("%s %s %s",args.target,name,scores[name]["summary"])
        else:
            if dict(model.sizes) != dict(time=86,lat=192,lon=288):
                raise ValueError(f"Invalid full submission shape {model.sizes}")
            np.testing.assert_allclose(model.lat.values,LAT,rtol=0,atol=1e-5)
            np.testing.assert_allclose(model.lon.values,LON,rtol=0,atol=1e-5)
            path = write_kaggle_submission_parquet(model,args.output/"submission_climx_native_v3.parquet",compression="zstd")
            result["file"] = verify_parquet(path)
    if scores:
        result["scores"] = scores
    return result


if __name__ == "__main__":
    main()
