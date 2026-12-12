"""Stage the four scored public native fields as soon as every source chunk is present."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import logging
import multiprocessing
from pathlib import Path
import time

import cftime
import h5py
import numpy as np

from prepare_v3 import DONOR_YEARS, NATIVE, NATIVE_STAGE, SCHEMA, StageJob, prepare_history, stage_variable
from climx_analog import LAT, LON, RELEASE, write_json
from climx_native import SCORED_DAILY_VARIABLES
from future_runner import projected_calendar
from inspect_available_native import PART_BYTES
from inspect_available_native import CachedRanges
from resume_xet import XetReader, size_and_xet


def attribute(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def required_blocks(ds: h5py.Dataset, available: set[int]) -> tuple[int, set[int]]:
    count = 0
    gaps = set()

    def index(chunk):
        nonlocal count
        count += 1
        first = chunk.byte_offset // PART_BYTES * PART_BYTES
        end = (chunk.byte_offset + chunk.size - 1) // PART_BYTES * PART_BYTES
        gaps.update(start for start in range(first,end + PART_BYTES,PART_BYTES) if start not in available)

    ds.id.chunk_iter(index)
    return count,gaps


def check(segments: Path, size: int, reader: XetReader | None,
          fields: tuple[str, ...]) -> tuple[np.ndarray,np.ndarray,np.ndarray,dict]:
    raw = CachedRanges(segments,size,source=reader,strict=True)
    with h5py.File(raw,"r") as dataset:
        latitude,longitude=dataset["lat"][:],dataset["lon"][:]
        np.testing.assert_allclose(latitude,LAT,atol=1e-5,rtol=0)
        np.testing.assert_allclose(longitude,LON,atol=1e-5,rtol=0)
        time_axis=dataset["time"]
        dates=cftime.num2date(time_axis[:],units=attribute(time_axis.attrs["units"]),
                              calendar=attribute(time_axis.attrs["calendar"]))
        np.testing.assert_array_equal(dates,projected_calendar().values)
        reports={}
        for name in fields:
            try:
                total,gaps=required_blocks(dataset[name],set(raw.cache))
            except OSError as error:
                reports[name]={"metadata_error":str(error)}
                continue
            if total!=len(dates):
                raise ValueError(f"Unexpected chunk count for {name}")
            reports[name]=sorted(gaps)
    return latitude,longitude,np.array([date.year for date in dates]),reports


def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scenario",choices=("ssp126","ssp585"))
    ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--fetch-metadata",action="store_true")
    ap.add_argument("--fields",nargs="+",choices=SCORED_DAILY_VARIABLES,default=SCORED_DAILY_VARIABLES)
    ap.add_argument("--check-only",action="store_true")
    args=ap.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s")
    source= NATIVE / f"{args.scenario}-public-parts-v2"
    info,file_id=size_and_xet(args.scenario)
    reader=XetReader(file_id,8) if args.fetch_metadata else None
    try:
        lat,lon,years,coverage=check(source,info["size"],reader,tuple(args.fields))
    finally:
        if reader:
            reader.close()
    paths={name:len(parts) for name,parts in coverage.items()}
    print("Missing source byte ranges by scored field",paths,flush=True)
    write_json(args.manifest,coverage)
    ready=[name for name in args.fields if not coverage[name]]
    if args.check_only or not ready:
        return 75 if any(paths.values()) else 0
    started=time.perf_counter()
    output=NATIVE_STAGE / args.scenario
    output.mkdir(parents=True,exist_ok=True)
    prepare_history(NATIVE,NATIVE_STAGE,True)
    jobs=[StageJob(source,output,name,(len(lat),len(lon)),years,True,info["size"])
          for name in ready]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        for name,elapsed in pool.map(stage_variable,jobs):
            logging.info("%s %s exact source field staged in %.1fs",args.scenario,name,elapsed)
    marker=output/"manifest.json"
    scored_ready=all((output/f"{name}_monthly.npy").is_file()
                     and (output/f"{name}_analog.npy").is_file()
                     and (output/f"{name}_truth.npy").is_file() for name in SCORED_DAILY_VARIABLES)
    if scored_ready and not marker.exists():
        write_json(marker,{"dataset_revision":RELEASE,"native":True,"schema":SCHEMA,
                           "official_filename":Path(info["path"]).name,"latitude":lat.tolist(),"longitude":lon.tolist(),
                           "donor_years":DONOR_YEARS.tolist(),"scored_source_fields":list(SCORED_DAILY_VARIABLES),
                           "official_sha256_when_complete":info["lfs"]["oid"],
                           "elapsed_seconds":time.perf_counter()-started})
    if scored_ready:
        print("All scored fields staged from original official bytes",flush=True)
    return 75 if any(paths.values()) else 0


if __name__=="__main__":
    raise SystemExit(main())
