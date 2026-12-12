"""Check the two nonoverlapping native-grid runs and score their union."""
from pathlib import Path
import sys

import numpy as np
import xarray as xr

import ensemble_check as experiment
from regional_check import regional_change
from v18_reference import (
    CLIMX_INDEX_COLUMNS, RAIN, THERMAL, TRAIN_SCENARIOS, official_score, read, record, sampled_score,
)
from run_temperature import rnNSE

ROOT = Path(__file__).resolve().parent
GEOMETRIES = ("pilot", "replication")
SECTIONS = {"nNSE": CLIMX_INDEX_COLUMNS, "temperature": THERMAL, "rain": RAIN}


def join_subsets(pieces):
    # Empty positions on the cross-product grid have zero truth variance and
    # drop out of the official metric. Every observed cell appears exactly once.
    lat = np.unique(np.concatenate([a for _,a,_ in pieces]))
    lon = np.unique(np.concatenate([b for _,_,b in pieces]))
    positions = np.zeros((len(lat),len(lon)), dtype=bool)
    masks = rnNSE._decode_mask()[0][lat[:,None],lon]
    frame = None
    for forecasts, rows, cols in pieces:
        idx = np.searchsorted(lat,rows)
        idy = np.searchsorted(lon,cols)
        if positions[idx[:,None],idy].any():
            raise ValueError("Overlap between pilot and replication")
        positions[idx[:,None],idy] = True
        if frame is None:
            frame = {key: np.zeros((len(CLIMX_INDEX_COLUMNS),len(ds.time),len(lat),len(lon)),dtype=np.float32)
                     for key,ds in forecasts.items()}
            dates = forecasts["actual"].time
        for key,ds in forecasts.items():
            np.testing.assert_array_equal(ds.time.values,dates.values)
            values = ds[list(CLIMX_INDEX_COLUMNS)].to_array().transpose("variable","time","lat","lon").values
            frame[key][:,:,idx[:,None],idy] = values
    merged = {key:xr.Dataset({column:(("time","lat","lon"),values[i]) for i,column in enumerate(CLIMX_INDEX_COLUMNS)},
                             coords={"time":dates.values,"lat":lat,"lon":lon})
              for key,values in frame.items()}
    n = int((positions & (masks >= 0)).sum())
    return merged, lat, lon, n


def subset(path, case):
    metadata = read(path/"scores.json")
    truth, stored, a, b = experiment.records(case, metadata["selector"])
    fields = {"actual": truth.isel(time=slice(1,None)), "archived48":stored.isel(time=slice(1,None))}
    for n in (64,96):
        receipt = read(path / f"{case}-{n}.json")
        assert receipt["holdout"] == case and case not in receipt["train"]
        for arm in ("location","guard") if receipt["corrected"] else ("location",):
            with xr.open_dataset(path / f"{case}-{n}-{arm}.nc") as ds:
                fields[f"{arm}{n}"] = ds.load()
    return fields, a, b


def change(values, old, new):
    return {metric: float(values[new][metric]-values[old][metric]) for metric in values[old]}


def summarize():
    out = {}
    for case in TRAIN_SCENARIOS:
        parts = [subset(ROOT / tag, case) for tag in GEOMETRIES]
        panels, lat, lon, cells = join_subsets(parts)
        actual = panels.pop("actual")
        assert cells == 373
        entries = {}
        for start,stop in ((2016,2100),(2016,2099),(2016,2057),(2058,2099)):
            years = slice(f"{start}-01-01",f"{stop}-01-01")
            y = actual.sel(time=years)
            scores = {}
            for tag,ds in panels.items():
                p = ds.sel(time=years)
                s = sampled_score(y,p,lat,lon)
                if start == 2016 and stop>=2099 and tag in ("location64","location96"):
                    official = official_score(y,p,lat,lon)
                    np.testing.assert_allclose([s[k] for k in official],list(official.values()),rtol=0,atol=1e-8)
                for group in ("temperature","rain"):
                    s[group] = float(np.mean([s[k] for k in SECTIONS[group]]))
                scores[tag] = s
            paired = regional_change(y,panels["location64"].sel(time=years),
                                     panels["location96"].sel(time=years),lat,lon)
            entries[f"{start}-{stop}"] = {"scores":scores,"effect":change(scores,"location64","location96"),
                                          "region_check":paired}
            if "guard64" in scores:
                for n in (64,96):
                    entries[f"{start}-{stop}"][f"guard{n}"] = change(scores,f"location{n}",f"guard{n}")
            print(case,start,stop,"64-96",round(paired["score_change"],8),
                  "temp, rain",*(round(entries[f"{start}-{stop}"]["effect"][k],7) for k in ("temperature","rain")),
                  "regions",paired["positive_contributions"], "range",paired["omit_one_range"], flush=True)
        out[case] = entries
    record(ROOT/"paired-check.json",{"cells":cells,"regions":46,"periods":out})
    for tag in out[TRAIN_SCENARIOS[0]]:
        cases = [out[case][tag] for case in TRAIN_SCENARIOS]
        print(tag,"mean", {m: round(float(np.mean([v["effect"][m] for v in cases])),8)
                           for m in ("nNSE","temperature","rain",*CLIMX_INDEX_COLUMNS)})
        for n in (64,96):
            changes = out["ssp370"][tag][f"guard{n}"]
            print("thresholds",tag,n,{key:round(changes[key],8) for key in ("nNSE","TR","ID","CSDI","WSDI")})


if __name__ == "__main__":
    summarize()
