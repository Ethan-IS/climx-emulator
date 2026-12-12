"""Replay the V12 daily minimum temperature using its original weather fits."""
from __future__ import annotations

import numpy as np

from calibrate_daily import correct_days
from calibrate_v5 import apply_temperature, fit_weather_changes
from future_model import estimate_tile_moments
from history_temperature import changes
from model_v3 import Calibration, DailyTileModel, daily_arrays, frequencies, temperature_adjustments
from regional_temperature import (
    ANCHOR_DAYS, STRENGTH, apply_daily, calibrate, sample_forecast, targets,
)
from run_v4 import WeatherTile, estimate_corrections, weather_batch
from run_v7 import EVENTS, V4_METHODS, Months
from seasonal_response import apply_asymmetry, fit as fit_season
from temperature_events import count_events, fit_event_adjustments
from weather_moments import summarize_field

FIELDS = ("tas", "tasmin")
MINIMUM = "tasmin"
THRESHOLD = EVENTS[MINIMUM]


def model_temperature(tile):
    strategy = tile.options[0]
    plan = tile.plans[strategy.name]
    grid = tile.latitude_slots, tile.longitude_slots
    roots = tile.root, tile.training, tile.state
    moments = estimate_tile_moments(*roots, *grid, ancillary_training=tile.ancillary_training)
    thermal = temperature_adjustments(*roots, plan, moments[0], moments[3], frequencies(plan),
                                      *grid, strategy.thermal)
    data = {field: daily_arrays(tile.root, plan, field, *grid) for field in FIELDS}
    return DailyTileModel(moments, data, Calibration(thermal, None, None), None)


def project_view(layout, months, days, monthly):
    if days is None:
        return layout, months, months if monthly else None
    source_slots = months.daily_slots[days]
    starts = np.flatnonzero(np.r_[True, np.diff(source_slots) != 0])
    lengths = np.diff(np.r_[starts, len(days)])
    local = np.repeat(np.arange(len(starts)), lengths)
    source = Months(starts, lengths, source_slots)
    projection = Months(starts, lengths, local) if monthly else None
    return tuple(part[days] for part in layout), source, projection


def fit_weather(job, layout, months, blend):
    tile = job.core
    daily = model_temperature(tile)
    method = V4_METHODS[MINIMUM]
    monthly = not job.daily_projection
    core = WeatherTile(tile, {"v4": {MINIMUM: method}}, False, monthly_projection=monthly)
    offset = estimate_corrections(core, daily, layout, months)[MINIMUM, method]

    def version4(first, view):
        dates, dates_months, projection = view
        weather = weather_batch(tile, daily, dates, first, FIELDS, ancillary=False, monthly=projection)
        weather[MINIMUM] = correct_days(weather[MINIMUM], offset, MINIMUM, dates_months, weather["tas"])
        return weather

    members = tile.options[0].members
    batches = range(0, members, tile.batch)
    view = project_view(layout, months, None, monthly)
    summary = None
    for first in batches:
        statistics = summarize_field(MINIMUM, version4(first, view)[MINIMUM], months.starts)
        summary = statistics if summary is None else summary + statistics
    tail = fit_weather_changes(tile.root, tile.training, tile.state, months, {MINIMUM: summary}, members,
                               tile.latitude_slots, tile.longitude_slots, {"cold-tail"})["cold-tail"]

    def version5(first, view):
        weather = version4(first, view)
        weather[MINIMUM] = apply_temperature(weather[MINIMUM], weather["tas"], view[1], tail, True)
        return weather

    events = None
    for first in batches:
        counts = count_events(version5(first, view)[MINIMUM], months.starts, MINIMUM).sum(axis=0, dtype=np.uint16)
        events = counts if events is None else events + counts
    event_shift = fit_event_adjustments(tile, {MINIMUM: events}, members)[MINIMUM]
    shape = (len(tile.latitude), len(tile.longitude))
    history = {field: (.82 * changes(tile, field)[0]).reshape(-1, *shape) for field in FIELDS}
    seasonal = {field: fit_season(tile, field, field == MINIMUM) for field in FIELDS}
    plan = tile.plans[tile.options[0].name]

    def generate(first, days=None):
        section = view if days is None else project_view(layout, months, days, monthly)
        dates, local, _ = section
        raw = version5(first, section)
        count = len(raw["tas"])
        assigned = plan.states[plan.assignments[:, first:first + count]].T
        delta = (tile.state.projected[None, :] - assigned).clip(-2.40, 2.40).astype(np.float32)
        delta[:, 0] = 0.
        stage8 = {}
        for field in reversed(FIELDS):
            projected = raw[field]
            for start in range(0, projected.shape[1], 730):
                part = slice(start, start + 730)
                chosen = part if days is None else days[part]
                values = projected[:, part]
                if field == MINIMUM:
                    taper = np.maximum(1. - np.abs(values - THRESHOLD) / 5., 0.)
                    values = values + taper * event_shift[local.daily_slots[part]]
                    values = np.minimum(values, raw["tas"][:, part])
                projected[:, part] = values + blend.apply(history[field], chosen)
            stage8[field] = projected
        np.minimum(stage8[MINIMUM], stage8["tas"], out=stage8[MINIMUM])
        years, day_of_year, _ = dates
        for field in FIELDS:
            response = seasonal[field]
            projected = stage8[field]
            levels = (tile.state.projected - response.control).clip(-2.60, 2.60).astype(np.float32)
            for start in range(0, projected.shape[1], 1460):
                part = slice(start, start + 1460)
                values = np.ascontiguousarray(projected[:, part]).reshape(count, len(years[part]), -1)
                updated = values + delta[:, years[part], None] * response.daily_shift[day_of_year[part]]
                if field == MINIMUM:
                    updated = apply_asymmetry(values, updated, delta, levels, response.daily_q,
                                               response.daily_q_slope, response.daily_q_extra,
                                               years[part], day_of_year[part])
                projected[:, part] = updated.reshape(projected[:, part].shape)
        np.minimum(stage8[MINIMUM], stage8["tas"], out=stage8[MINIMUM])
        return stage8

    return generate


def regional_v12(fields, fitted, blend, days=None):
    minimum = fields[MINIMUM]
    count, _, height, width = minimum.shape
    first = 365 if days is None else 0
    for start in range(first, minimum.shape[1], 730):
        part = slice(start, start + 730)
        chosen = part if days is None else days[part]
        daily = minimum[:, part]
        length = daily.shape[1]
        coefficients = np.stack([blend.apply(fitted.adjustments[..., key], chosen) for key in range(3)], axis=-1)
        pivot = blend.apply(fitted.pivot, chosen)
        minimum[:, part] = apply_daily(np.ascontiguousarray(daily).reshape(count, length, -1),
                                       coefficients.reshape(length, -1, 3), pivot.reshape(length, -1),
                                       STRENGTH["regional-bias-shrunk"]).reshape(count, length, height, width)
    np.minimum(minimum, fields["tas"], out=minimum)
    return fields


def replay(job, layout, months, blend, regions):
    tile = job.core
    generate = fit_weather(job, layout, months, blend)
    target = targets(tile, regions)
    sums = np.zeros_like(target.mean, dtype=np.float64)
    derivatives = np.zeros((*target.mean.shape, 3), dtype=np.float64)
    members = tile.options[0].members
    for first in range(0, members, tile.batch):
        fields = generate(first, ANCHOR_DAYS)
        moments, gradients = sample_forecast(fields[MINIMUM], target)
        sums += moments
        derivatives += gradients
    correction = calibrate(target, sums / members, derivatives / members)

    def weather(first, days=None):
        return regional_v12(generate(first, days), correction, blend, days)

    return weather
