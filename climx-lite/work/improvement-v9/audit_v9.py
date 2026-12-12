"""Recompute all 15 V9 indices independently from a joint native daily forecast."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import xarray as xr

from reference_v9 import TEST_SCENARIO, V8_TEMPERATURE, matched_jobs, v7_reference
from rain_aerosol import calibrated, fit_aerosol_effects
from rain_margins import MARGINAL_MODES, SUPPORTED, calibrate_margins, taper
from run_v8 import (
    CLIMX_INDEX_COLUMNS, DIMENSIONS, TEMPERATURE, MonthBlend, Months, calendar_layout, daily_shifts,
    equivalent_annual_indices, history_for, indices_xclim, projected_calendar, read, write_indices, write_json,
)
from run_v7 import baseline
from run_v9 import base_parameters
from calibrate_spells import adjust
from rain_spells import seasons


def replay(args) -> dict:
    mode = read(args.selection)["selected"]
    reference = args.reference or v7_reference(TEST_SCENARIO)
    jobs, record = matched_jobs(TEST_SCENARIO, args.out, reference, rows=[args.row])
    original, = jobs
    job = replace(original, full_weather=True)
    tile = job.core
    members = tile.options[0].members
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    labels = layout[0] * 4 + seasons(layout[2])
    blend = MonthBlend.create(months)
    thermal = daily_shifts(tile)[V8_TEMPERATURE]
    raw = baseline(job, layout, months)
    prior = base_parameters(job, None, labels, reference)
    if mode in MARGINAL_MODES:
        def rain_only(first: int) -> np.ndarray:
            return raw(first, only_rain=True)["pr"]

        rain, _ = calibrate_margins(job, rain_only, prior, layout, labels)
        if mode == SUPPORTED:
            rain = taper(job, prior, rain)
    else:
        effects, _ = fit_aerosol_effects(tile, (mode,))
        rain = calibrated(prior, effects[mode])
    coords = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    history = history_for(tile)
    indices_xclim._PERCENTILE_CACHE.clear()
    total = None
    for first in range(0, members, tile.batch):
        weather = raw(first)
        weather["pr"] = adjust(weather["pr"], labels, rain, 1., 1.)
        for start in range(0, len(calendar), 730):
            days = slice(start, start + 730)
            for field in TEMPERATURE:
                weather[field][:, days] += blend.apply(thermal[field], days)
        np.minimum(weather["tasmin"], weather["tas"], out=weather["tasmin"])
        np.maximum(weather["tasmax"], weather["tas"], out=weather["tasmax"])
        if not all(np.isfinite(values).all() for values in weather.values()) or np.any(weather["pr"] < 0.):
            raise ValueError("The independent V9 daily rain or temperature is invalid")
        daily = xr.Dataset({field: (DIMENSIONS, values) for field, values in weather.items()}, coords=coords)
        annual = equivalent_annual_indices(daily, history, group_years=tile.index_years, columns=CLIMX_INDEX_COLUMNS)
        subtotal = annual.fillna(0).astype(np.float64).sum("realization")
        total = subtotal if total is None else total + subtotal
    write_indices((total / members).astype(np.float32), args.out / f"tile-{args.row:03d}-v9.nc")
    return {"row": args.row, "selected": mode, "grid_locations": len(tile.latitude) * len(tile.longitude),
            "members": members, "years": 86, "indices": len(CLIMX_INDEX_COLUMNS), "configuration": record}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--row", type=int, default=74)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = replay(args)
    write_json(args.out / "audit.json", result)
    print(f"Independently recalculated {result['indices']} indices at {result['grid_locations']} native cells", flush=True)


if __name__ == "__main__":
    main()
