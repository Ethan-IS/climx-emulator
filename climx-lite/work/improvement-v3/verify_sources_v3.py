"""Check official weather bytes and staged native analog data."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np

from prepare_v3 import DONOR_YEARS, NATIVE, NATIVE_STAGE, TRAIN_SCENARIOS, VARIABLES
from climx_analog import write_json
from climx_native import as_daily_hdf5
from download_native import metadata


def verify(scenario: str, expected: dict) -> str:
    path=NATIVE/Path(expected["path"]).name
    if path.stat().st_size != expected["size"]:
        raise ValueError(f"Unexpected size for {path.name}")
    with path.open("rb") as file:
        checksum=hashlib.file_digest(file,"sha256").hexdigest()
    if checksum != expected["lfs"]["oid"]:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    with h5py.File(path,"r") as raw:
        for field in VARIABLES:
            analog=np.load(NATIVE_STAGE/scenario/f"{field}_analog.npy",mmap_mode="r")
            daily=as_daily_hdf5(raw,field)
            for donor,day in ((0,0),(len(DONOR_YEARS)//2,182),(len(DONOR_YEARS)-1,364)):
                offset=(DONOR_YEARS[donor]-2015)*365+day
                np.testing.assert_array_equal(analog[donor,day],daily[0,offset])
    print(scenario,checksum,"seven fields checked against the staged analog arrays",flush=True)
    return checksum


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios",nargs="+",choices=TRAIN_SCENARIOS)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    official={Path(entry["path"]).stem.split("_")[-1]:entry
              for entry in metadata(tuple(f"train_{name}" for name in args.scenarios))}
    verified={name:verify(name,official[name]) for name in args.scenarios}
    write_json(args.out,verified)


if __name__=="__main__":
    main()
