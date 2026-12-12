from pathlib import Path
import tempfile

import h5py
import numpy as np
import xarray as xr

from climx_analog import SEED, VARIABLES, official_file
from climx_native import (
    HISTORICAL_SUFFIX, REFERENCE_VARIABLES, Tile, annual_by_batches, array_metadata,
    day_bounds, make_history_tile, training_analog_years,
)

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    source = official_file(Path("data/lite"), HISTORICAL_SUFFIX)
    latitude, longitude, historical_time = array_metadata(source)
    latitude, longitude = latitude[:2], longitude[:3]
    ensemble = 4
    years = training_analog_years(ensemble)
    start_ref, stop_ref = day_bounds(historical_time, 1961, 1990)
    with h5py.File(source) as handle:
        for name in VARIABLES:
            donor = []
            for year in years:
                start, stop = day_bounds(historical_time, year, year)
                donor.append(handle[name][0, start:stop, :2, :3])
            np.save(root / f"analog_{name}.npy", np.stack(donor))
            if name in REFERENCE_VARIABLES:
                np.save(root / f"history_{name}.npy", handle[name][0, start_ref:stop_ref, :2, :3])

    batched = Tile(root, root, root, "ssp245", (0, 1), (0, 1, 2), 0, False, 2, 0.65)
    serial = Tile(root, root, root, "ssp245", (0, 1), (0, 1, 2), 0, False, 1, 0.65)
    historical = make_history_tile(batched, latitude, longitude, stop_ref - start_ref)
    calendar = xr.DataArray(
        xr.date_range("2015-01-01 12:00:00", periods=31389, freq="D", calendar="noleap", use_cftime=True), dims="time",
    )
    generator = np.random.default_rng(SEED)
    assignments = np.stack([generator.permutation(ensemble) for _ in range(86)])
    weights = {
        "target_warming": np.linspace(288, 290, 86),
        "donor_warming": np.linspace(287.3, 288.1, ensemble),
        "slopes": np.zeros((12, 2, 3, len(VARIABLES)), dtype=np.float32),
    }
    prediction, peak = annual_by_batches(batched, calendar, historical, latitude, longitude, weights, assignments)
    control, control_peak = annual_by_batches(serial, calendar, historical, latitude, longitude, weights, assignments)
    xr.testing.assert_allclose(prediction, control)
    assert peak == control_peak
    assert dict(prediction.sizes) == {"time": 86, "lat": 2, "lon": 3}
    assert np.isfinite(prediction.to_array().values).all()
    print(f"Batched official indices match serial execution over all 15 indices, {peak:.2f} mm/day peak")
