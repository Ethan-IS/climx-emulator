"""Verify an archive submission tile directly from the published source bundle."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import xarray as xr


WORK=Path(__file__).resolve().parents[1]
EVIDENCE=WORK/"improvement-v3"


def link(source: Path, path: Path) -> None:
    if not path.exists():
        path.symlink_to(source,target_is_directory=source.is_dir())


def main() -> None:
    final=EVIDENCE/"native-final"
    archive=(WORK/"../../outputs/ClimX-V3/ClimX-V3-reproduction.zip").resolve()
    space=EVIDENCE/"archive-spike"
    space.mkdir(exist_ok=True)
    with ZipFile(archive) as source:
        if source.testzip() is not None:
            raise OSError("Damaged run archive")
        source.extractall(space)
    root=space/"ClimX-v3"
    native=root/"data/native"
    native.mkdir(parents=True,exist_ok=True)
    link(WORK/"data/lite",root/"data/lite")
    link(WORK/"data/native/cache",native/"cache")
    for file in (WORK/"data/native").glob("*.nc"):
        link(file,native/file.name)
    staged=native/"future-v3"
    staged.mkdir(exist_ok=True)
    original=WORK/"data/native/future-v3"
    link(original/"native-historical-gmst.npz",staged/"native-historical-gmst.npz")
    run=json.loads((final/"configuration.json").read_text())
    for name in run["train"]:
        case=staged/name
        case.mkdir(exist_ok=True)
        for file in (original/name).iterdir():
            if "analog-by-latitude" not in file.name:
                link(file,case/file.name)
    args=[sys.executable,"improvement-v3/run_v3.py","native","ssp245","--train",*run["train"],
          "--extra-forcing",*run["forcing_only_training"],"--ancillary-train",*run["ancillary_training"],
          "--strategies",*run["strategies"],"--tile",str(run["tile_size"]),"--batch",str(run["batch"]),
          "--index-years",str(run["index_years"]),"--workers","1","--smoke","--output","smoke"]
    subprocess.run(args,cwd=root,check=True)
    name=f"tile-000-{run['strategies'][0]}.nc"
    difference={}
    with xr.open_dataset(final/name) as expected, xr.open_dataset(root/"smoke"/name) as current:
        for field in current.data_vars:
            selected=expected[field].sel(lat=current.lat,lon=current.lon).values
            calculated=current[field].values
            np.testing.assert_allclose(selected,calculated,rtol=0,atol=1e-5)
            difference[field]=float(np.max(np.abs(selected-calculated)))
    report={"years":86,"coordinates":8,"indices":len(difference),
            "maximum_absolute_error":max(difference.values()),"differences":difference}
    (EVIDENCE/"archive-replay-verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
