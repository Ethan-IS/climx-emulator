"""Dispatch the official ClimX index functions on calendar-equivalent partitions."""
import inspect

import numpy as np
import xarray as xr

from climx_analog import CLIMX_INDEX_COLUMNS, annual_indices, indices_xclim

INDEPENDENT = tuple(name for name in CLIMX_INDEX_COLUMNS if name != "Rx5day")
DAILY_VARIABLES = ("tas", "tasmin", "tasmax", "pr")

def calculate_partition(daily: xr.Dataset, history: xr.Dataset, columns=INDEPENDENT) -> xr.Dataset:
    indices = {}
    for name in columns:
        function = indices_xclim.SELECTED_INDICES[name]
        options = {"historical_data_path": history} if "historical_data_path" in inspect.signature(function).parameters else {}
        if name in {"TXx", "TNn"}:
            options["freq"] = "YS"
        value = function(daily, **options)
        if value.sizes["time"] != 1:
            raise ValueError(f"{name} did not return a single value per projected year")
        indices[name] = value.isel(time=0, drop=True)
    return xr.Dataset(indices)

def equivalent_annual_indices(
    daily: xr.Dataset, history: xr.Dataset, group_years: int = 8, columns=CLIMX_INDEX_COLUMNS,
) -> xr.Dataset:
    independent = tuple(name for name in columns if name != "Rx5day")
    yearly, days = np.unique(daily.time.dt.year.values, return_counts=True)
    if not (np.all(days[:-1] == 365) and days[-1] in (364, 365)):
        raise ValueError("Expected complete no-leap years and the published final-day boundary")
    if not independent:
        return annual_indices(daily, history, tuple(columns))
    normalized_time = xr.date_range(
        "2001-01-01 12:00:00", periods=365, freq="D", calendar="noleap", use_cftime=True,
    )
    starts = np.r_[0, np.cumsum(days)]
    layouts = {name: daily[name].transpose("realization", "time", "lat", "lon").values
               for name in DAILY_VARIABLES if name in daily}
    count_realizations = daily.sizes["realization"]
    spatial = daily.sizes["lat"], daily.sizes["lon"]
    groups = [(start, min(start + group_years, len(yearly)-1), 365)
              for start in range(0, len(yearly)-1, group_years)]
    groups.append((len(yearly)-1, len(yearly), int(days[-1])))
    results = []
    for start, stop, days_per_year in groups:
        time_values = np.array([np.datetime64(f"{year}-01-01", "ns") for year in yearly[start:stop]])
        subset = xr.Dataset(
            {
                name: (
                    ("realization", "projection_year", "time", "lat", "lon"),
                    layout[:, starts[start]:starts[stop]].reshape(count_realizations, stop-start, days_per_year, *spatial),
                )
                for name, layout in layouts.items()
            },
            coords={"projection_year": time_values, "time": normalized_time[:days_per_year],
                    "lat": daily.lat, "lon": daily.lon},
        )
        results.append(calculate_partition(subset, history, independent).rename(projection_year="time"))
    merged = xr.concat(results, dim="time")
    if "Rx5day" in columns:
        merged["Rx5day"] = annual_indices(daily, history, ("Rx5day",))["Rx5day"]
    return merged[list(columns)]
