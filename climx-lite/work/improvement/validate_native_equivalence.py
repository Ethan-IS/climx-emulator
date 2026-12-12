from pathlib import Path
import time

import numpy as np
import xarray as xr

from climx_native import Tile, build_tile

working = Path("improvement/native-final")
scratch = Path("improvement/native-equivalence")
lat_indices = tuple(range(4, 8))
tile = Tile(Path("data/native/cache"), working / "ssp245_parameters.npz", scratch,
            "ssp245", lat_indices, tuple(range(288)), 0, False, 2, 0.65)
started = time.perf_counter()
build_tile(tile)
with xr.open_dataset(working / "native-004.nc") as original, xr.open_dataset(scratch / "native-004.nc") as optimized:
    xr.testing.assert_allclose(original, optimized, rtol=1e-6, atol=1e-6)
    for name in optimized:
        difference = np.max(np.abs(original[name].values - optimized[name].values))
        print(name, "max absolute difference", difference)
print(f"Repeated a complete native tile in {time.perf_counter()-started:.1f}s with equivalent outputs.")
