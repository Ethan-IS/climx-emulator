"""Replay the V13 daily maximum from its two temperature fields."""
from __future__ import annotations

import numpy as np

from calibrate_daily import correct_days
from calibrate_v5 import apply_temperature, fit_weather_changes
from future_model import estimate_tile_moments
from history_temperature import changes
from model_v3 import Calibration, DailyTileModel, daily_arrays, frequencies, temperature_adjustments
from night_replay import project_view
from run_v4 import WeatherTile, estimate_corrections, weather_batch
from run_v7 import EVENTS, V4_METHODS
from seasonal_response import apply_asymmetry, fit as fit_season
from temperature_events import count_events, fit_event_adjustments
from weather_moments import summarize_field

HIGH = "tasmax"
FIELDS = ("tas", HIGH)


def fit_daylight(job, layout, months, blend):
    tile = job.core
    method = V4_METHODS[HIGH]
    plan = tile.plans[tile.options[0].name]
    grid = tile.latitude_slots, tile.longitude_slots
    training = tile.root, tile.training, tile.state
    moments = estimate_tile_moments(*training, *grid, ancillary_training=tile.ancillary_training)
    thermal = temperature_adjustments(*training, plan, moments[0], moments[3], frequencies(plan),
                                      *grid, tile.options[0].thermal)
    donors = {name: daily_arrays(tile.root, plan, name, *grid) for name in FIELDS}
    model = DailyTileModel(moments, donors, Calibration(thermal, None, None), None)
    monthly = not job.daily_projection
    request = WeatherTile(tile, {"v4": {HIGH: method}}, False, monthly_projection=monthly)
    correction = estimate_corrections(request, model, layout, months)[HIGH, method]

    def version4(first, view):
        dates, local, projection = view
        weather = weather_batch(tile, model, dates, first, FIELDS, ancillary=False, monthly=projection)
        weather[HIGH] = correct_days(weather[HIGH], correction, HIGH, local, weather["tas"])
        return weather

    all_dates = project_view(layout, months, None, monthly)
    members = tile.options[0].members
    batches = range(0, members, tile.batch)
    moments = None
    for first in batches:
        weather = version4(first, all_dates)
        daily_moments = summarize_field(HIGH, weather[HIGH], months.starts)
        moments = daily_moments if moments is None else moments + daily_moments
    warmer = fit_weather_changes(*training, months, {HIGH: moments}, members, *grid, {"warm-tail"})["warm-tail"]

    def version5(first, view):
        weather = version4(first, view)
        weather[HIGH] = apply_temperature(weather[HIGH], weather["tas"], view[1], warmer, False)
        return weather

    counts = None
    for first in batches:
        count = count_events(version5(first, all_dates)[HIGH], months.starts, HIGH).sum(axis=0, dtype=np.uint16)
        counts = count if counts is None else counts + count
    event = fit_event_adjustments(tile, {HIGH: counts}, members)[HIGH]
    shape = len(tile.latitude), len(tile.longitude)
    shifts = {name: (.82 * changes(tile, name)[0]).reshape(-1, *shape) for name in FIELDS}
    seasonal = {name: fit_season(tile, name, name == HIGH) for name in FIELDS}

    def generate(first, days):
        view = project_view(layout, months, days, monthly)
        weather = version5(first, view)
        years, day_of_year, _ = view[0]
        local, _ = view[1:]
        count = len(weather["tas"])
        states = plan.states[plan.assignments[:, first:first + count]].T
        delta = (tile.state.projected[None, :] - states).clip(-2.40, 2.40).astype(np.float32)
        delta[:, 0] = 0.
        for start in range(0, len(days), 730):
            part = slice(start, start + 730)
            selected = days[part]
            high = weather[HIGH][:, part]
            taper = np.maximum(1. - abs(high - EVENTS[HIGH]) / 5., 0.)
            high = np.maximum(high + taper * event[local.daily_slots[part]], weather["tas"][:, part])
            weather["tas"][:, part] += blend.apply(shifts["tas"], selected)
            weather[HIGH][:, part] = high + blend.apply(shifts[HIGH], selected)
        np.maximum(weather[HIGH], weather["tas"], out=weather[HIGH])
        for name in FIELDS:
            fit = seasonal[name]
            levels = (tile.state.projected - fit.control).clip(-2.60, 2.60).astype(np.float32)
            current = weather[name]
            for start in range(0, len(days), 1460):
                part = slice(start, start + 1460)
                values = np.ascontiguousarray(current[:, part]).reshape(count, len(years[part]), -1)
                revised = values + delta[:, years[part], None] * fit.daily_shift[day_of_year[part]]
                if name == HIGH:
                    revised = apply_asymmetry(values, revised, delta, levels, fit.daily_q, fit.daily_q_slope,
                                              fit.daily_q_extra, years[part], day_of_year[part])
                current[:, part] = revised.reshape(current[:, part].shape)
        np.maximum(weather[HIGH], weather["tas"], out=weather[HIGH])
        return weather[HIGH], weather["tas"]

    return generate
