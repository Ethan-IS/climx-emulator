from pathlib import Path
import time

import numpy as np
import xarray as xr

from climx_analog import annual_indices
from climx_native import Tile, make_history_tile, tile_arrays

cache = Path("data/native/cache")
ls, os = tuple(range(40, 44)), tuple(range(0, 288, 4))
tile = Tile(cache, cache, cache, "ssp245", ls, os, 0, False, 2, 0.65)
lat = -90 + np.array(ls) * 180 / 191
lon = np.array(os) * 1.25
time_axis = xr.date_range("2015-01-01 12:00:00", periods=31389, freq="D", calendar="noleap", use_cftime=True)
history = make_history_tile(tile, lat, lon, 10950)
days = np.arange(len(time_axis)) % 365
yy = np.arange(len(time_axis)) // 365
dataset = xr.Dataset(coords={"time": time_axis, "lat": lat, "lon": lon})
for name in ("tas", "tasmin", "tasmax", "pr"):
    analogs = tile_arrays(tile, name, "analog")
    samples = np.array([(yy + seed) % 12 for seed in (0, 1)])
    values = analogs[samples, days[None, :]].copy(order="C")
    dataset[name] = (("realization", "time", "lat", "lon"), values)
results = {}
for order in ("original", "time_last", "original"):
    start = time.perf_counter()
    if order == "time_last":
        arr = dataset.transpose("realization", "lat", "lon", "time")
        for name in arr:
            arr[name].data = np.ascontiguousarray(arr[name].data)
    else:
        arr = dataset
    sample = annual_indices(arr, history)
    print(order, round(time.perf_counter() - start, 2), flush=True)
    results[order] = sample
for name in results["original"]:
    left = results["original"][name].transpose("realization", "time", "lat", "lon")
    right = results["time_last"][name].transpose("realization", "time", "lat", "lon")
    np.testing.assert_allclose(left.values, right.values, rtol=1e-6, atol=1e-6)
print("All 15 outputs agree in the working native layout benchmark")
