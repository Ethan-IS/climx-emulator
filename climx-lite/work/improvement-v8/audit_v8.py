"""Recompute every official index for a V8 production tile from joint daily fields."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from run_v8 import (
    BASE, CLIMX_INDEX_COLUMNS, DIMENSIONS, HERE, TEMPERATURE, WORK, MonthBlend, Months,
    calendar_layout, daily_shifts, equivalent_annual_indices, history_for, jobs_for, native_reference,
    projected_calendar, read, write_indices, write_json,
)
from run_v7 import baseline
from calibrate_spells import Adjustment, adjust as apply_spells
from rain_spells import seasons


def replay(args) -> dict:
    compared = read(args.comparison)
    selected = {name: item["selected"] for name, item in compared["selections"].items()}
    args.variants, args.full_weather, args.index_years, args.replay_rows = [BASE], True, 20, []
    args.rows = [args.row]
    jobs, record = jobs_for(args, native_reference(args.reference))
    job, = jobs
    tile = job.core
    members = tile.options[0].members
    calendar = projected_calendar()
    layout = calendar_layout(calendar)
    months = Months.from_calendar(layout[0], layout[2])
    blend = MonthBlend.create(months)
    labels = layout[0] * 4 + seasons(layout[2])
    stem = f"tile-{tile.first_row:03d}"
    raw = baseline(job, layout, months)
    historical = daily_shifts(tile)[selected["temperature"]] if selected["temperature"] else None
    if selected["rain"]:
        from rain_context import rain_weather
        context = rain_weather(job, args.reference_v7, layout, months)
    else:
        with np.load(args.reference_v7 / f"{stem}-rain-parameters.npz") as source:
            retained_rain = Adjustment(**dict(source))
    history = history_for(tile)
    coords = {"time": calendar.values, "lat": tile.latitude, "lon": tile.longitude}
    total = None
    for start in range(0, members, tile.batch):
        weather = raw(start)
        if selected["rain"]:
            _, rain = next(context(start, (selected["rain"],)))
            weather["pr"] = rain["pr"]
        else:
            weather["pr"] = apply_spells(weather["pr"], labels, retained_rain, 1., 1.)
        if historical:
            for first in range(0, len(calendar), 730):
                window = slice(first, first + 730)
                for field in TEMPERATURE:
                    weather[field][:, window] += blend.apply(historical[field], window)
            np.minimum(weather["tasmin"], weather["tas"], out=weather["tasmin"])
            np.maximum(weather["tasmax"], weather["tas"], out=weather["tasmax"])
        if not all(np.isfinite(values).all() for values in weather.values()) or np.any(weather["pr"] < 0.):
            raise ValueError("Non-finite or negative daily weather in independent V8 replay")
        daily = xr.Dataset({field: (DIMENSIONS, values) for field, values in weather.items()}, coords=coords)
        annual = equivalent_annual_indices(daily, history, group_years=tile.index_years, columns=CLIMX_INDEX_COLUMNS)
        subtotal = annual.fillna(0).astype(np.float64).sum("realization")
        total = subtotal if total is None else total + subtotal
        del weather, daily, annual
    write_indices((total / members).astype(np.float32), args.out / f"{stem}-v8.nc")
    return {"row": args.row, "grid_locations": len(tile.latitude) * len(tile.longitude), "members": members,
            "years": 86, "indices": 15, "selection": selected, "configuration": record}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--row", type=int, default=74)
    parser.add_argument("--reference", type=Path, default=WORK / "improvement-v6/native-final")
    parser.add_argument("--reference-v7", type=Path, default=WORK / "improvement-v7/native-final")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = replay(args)
    write_json(args.out / "audit.json", receipt)
    print(f"Independently recalculated all 15 indices at {receipt['grid_locations']} cells", flush=True)


if __name__ == "__main__":
    main()
