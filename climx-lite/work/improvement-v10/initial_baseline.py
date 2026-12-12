"""Calculate only the daily baseline needed for the initialization experiment."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from run_temperature import ADDITIONAL_HOLDOUT, WORK
from run_v7 import (
    EVENTS, SCORED_DAILY_VARIABLES, V4_METHODS, WeatherTile, adjust_events, apply_rain, apply_temperature,
    correct_days, count_events, estimate_corrections, fit_event_adjustments, fit_weather_changes,
    summarize_field, train_tile, weather_batch,
)
from calibrate_daily import WeatherMoments, fit_adjustments
from calibrate_spells import Adjustment, adjust
from history_temperature import daily_shifts
from rain_spells import seasons
from run_v9 import base_parameters
from temperature_check import MonthBlend

MONTHS = 13
DAYS = slice(0, 365 + 31)
SCORE_DAYS = slice(0, 365)


def fitting_first_year(job, layout, months):
    tile = job.core
    strategy = tile.options[0]
    members = strategy.members
    batches = range(0, members, tile.batch)
    projection = not job.daily_projection
    yearly_layout = tuple(array[DAYS] for array in layout)
    yearly_months = replace(months, starts=months.starts[:MONTHS], day_counts=months.day_counts[:MONTHS],
                            daily_slots=months.daily_slots[DAYS])
    shape = (len(tile.latitude), len(tile.longitude))
    slots = yearly_layout[0] * 4 + seasons(yearly_layout[2])
    model = train_tile(tile.root, tile.training, tile.state, tile.plans[strategy.name], strategy,
                       tile.latitude_slots, tile.longitude_slots, ancillary_training=tile.ancillary_training,
                       include_ancillary=False)

    # The V4 minimum-temperature adjustment averages over the full horizon. Other
    # fitted corrections depend on each projected month. January 2016 supplies
    # the final two days of look-ahead to the centered five-day rain transform.
    full = WeatherTile(tile, {"v4": {"tasmin": V4_METHODS["tasmin"]}}, False, monthly_projection=projection)
    v4 = estimate_corrections(full, model, layout, months)
    moments = WeatherMoments.create(("tasmax", "pr"), (), shape)
    early_moments = WeatherMoments({field: values[:, :MONTHS] for field, values in moments.counts.items()}, {})

    def raw(first):
        return weather_batch(tile, model, yearly_layout, first, SCORED_DAILY_VARIABLES,
                             ancillary=False, monthly=yearly_months if projection else None)

    examples = {first: raw(first) for first in batches}
    for fields in examples.values():
        early_moments.add(fields, yearly_months)
    v4.update(fit_adjustments(tile.root, tile.training, tile.state, model, months, moments,
                              members, tile.latitude_slots, tile.longitude_slots,
                              {field: (V4_METHODS[field],) for field in ("tasmax", "pr")}))
    for fields in examples.values():
        for field, method in V4_METHODS.items():
            fields[field] = correct_days(fields[field], v4[field, method], field, yearly_months, fields["tas"])

    annual_moments = {}
    for fields in examples.values():
        for name in (*EVENTS, "pr"):
            local = summarize_field(name, fields[name], yearly_months.starts)
            if name not in annual_moments:
                annual_moments[name] = np.zeros((len(months.starts), *local.shape[1:]), dtype=local.dtype)
            annual_moments[name][:MONTHS] += local
    v5 = fit_weather_changes(tile.root, tile.training, tile.state, months, annual_moments, members,
                             tile.latitude_slots, tile.longitude_slots, {"cold-tail", "warm-tail", "storm-excess"})
    counters = {}
    for fields in examples.values():
        fields["tasmin"] = apply_temperature(fields["tasmin"], fields["tas"], yearly_months, v5["cold-tail"], True)
        fields["tasmax"] = apply_temperature(fields["tasmax"], fields["tas"], yearly_months, v5["warm-tail"], False)
        fields["pr"] = apply_rain(fields["pr"], yearly_months, None, v5["storm-excess"])
        for field in EVENTS:
            hits = count_events(fields[field], yearly_months.starts, field).sum(axis=0, dtype=np.uint16)
            if field not in counters:
                counters[field] = np.zeros((len(months.starts), *hits.shape[1:]), dtype=hits.dtype)
            counters[field][:MONTHS] += hits
    offsets = fit_event_adjustments(tile, counters, members)
    if tile.target == ADDITIONAL_HOLDOUT:
        path = WORK / "improvement-v9" / "validation-ssp585" / f"tile-{tile.first_row:03d}-aerosol-parameters.npz"
        with np.load(path, allow_pickle=False) as saved:
            rain = Adjustment(**{name: saved[f"v8-{name}"] for name in Adjustment.__dataclass_fields__})
    else:
        rain = base_parameters(job, None, slots, job.reference)
    blend = MonthBlend.create(months)
    shifts = daily_shifts(tile)["historical-pattern"]
    for first, fields in examples.items():
        weather = adjust_events(fields, yearly_months, offsets)
        for field, offset in shifts.items():
            weather[field] = weather[field] + blend.apply(offset, DAYS)
        np.minimum(weather["tasmin"], weather["tas"], out=weather["tasmin"])
        np.maximum(weather["tasmax"], weather["tas"], out=weather["tasmax"])
        weather["pr"] = adjust(weather["pr"], slots, rain, 1., 1.)
        examples[first] = {field: value[:, SCORE_DAYS].copy() for field, value in weather.items()}
    return examples
