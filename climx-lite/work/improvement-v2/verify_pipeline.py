"""Check that the production daily emulator invokes the same 15 official indices."""
import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr

from native_inputs import STAT_ROOT
from climx_analog import CLIMX_INDEX_COLUMNS, VARIABLES, annual_indices, calendar_layout, write_json
from climx_native import DEFAULT_CACHE, SCORED_DAILY_VARIABLES, Tile, make_history_tile
from annual_partitions import equivalent_annual_indices
from future_model import analog_plan, daily_bank, estimate_tile_moments, learn_gmst, project_field
from future_runner import DIMENSIONS, projected_calendar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.configuration.read_text())
    assert config["variants"] == ["future_spread"]
    training = tuple(config["training"])
    state = learn_gmst(training, config["target"], lite_forcing_training=tuple(config["lite_forcing_training"]))
    plan = analog_plan(state, training, config["ensemble"], matched=False)
    lat_idx, lon_idx = np.array([40, 90, 160]), np.array([22, 130, 251])
    manifest = json.loads((DEFAULT_CACHE / "reference.json").read_text())
    lat, lon = np.array(manifest["latitude"])[lat_idx], np.array(manifest["longitude"])[lon_idx]
    tile = Tile(DEFAULT_CACHE, Path("."), Path("."), config["target"], tuple(lat_idx), tuple(lon_idx), 0, False, 2, .65)
    history = make_history_tile(tile, lat, lon, manifest["reference_time_size"])
    calendar = projected_calendar()
    years, days, months = calendar_layout(calendar)
    selected = plan.assignments[years, :2].T
    moments = estimate_tile_moments(STAT_ROOT, training, state, lat_idx, lon_idx)
    generated, ranges = {}, {}
    for name in VARIABLES:
        bank = daily_bank(STAT_ROOT, plan, name, lat_idx, lon_idx)
        forecast = project_field(
            name, bank, selected, days, months, plan.states[selected], state.projected[years], moments, True,
        )
        assert np.isfinite(forecast).all()
        ranges[name] = [float(forecast.min()), float(forecast.max())]
        if name in SCORED_DAILY_VARIABLES:
            generated[name] = (DIMENSIONS, forecast)
    np.minimum(generated["tasmin"][1], generated["tas"][1], out=generated["tasmin"][1])
    np.maximum(generated["tasmax"][1], generated["tas"][1], out=generated["tasmax"][1])
    daily = xr.Dataset(generated, coords={"lat": lat, "lon": lon, "time": calendar.values})
    batched = equivalent_annual_indices(daily, history, group_years=20)
    for cast in range(2):
        direct = annual_indices(daily.isel(realization=cast, drop=True), history)
        for index in CLIMX_INDEX_COLUMNS:
            xr.testing.assert_allclose(direct[index], batched[index].isel(realization=cast, drop=True), rtol=0, atol=0)
    write_json(args.out, {"index_count": 15, "years": 86, "realizations": 2, "native_points": 9,
                          "official_annual_indices_equal": True, "sample_daily_ranges": ranges})


if __name__ == "__main__":
    main()
