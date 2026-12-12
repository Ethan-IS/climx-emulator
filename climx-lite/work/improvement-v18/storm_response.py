"""Teach a daily precipitation emulator the frequency and intensity of rain regimes."""

import numpy as np
from numba import njit

from local_response import ANCHORS, BLOCK, FUTURE, blocks, predict, temperature_response
from rain_spells import DAYS, MM_PER_DAY, ROLL_PEAK, RUN_BINS, STAY, TRIAL, WET, WET_EXCESS
from calibrate_spells import rolling_tail
from seasonal_rain import staged

MODES = ("wet-transition", "wet-and-storm")
HISTORY_BLOCKS = 4


def encode(summary):
    """Keep marginal wetness, weather transitions and conditional rain amounts distinct."""
    dry_index = slice(TRIAL, TRIAL + RUN_BINS)
    wet_index = slice(TRIAL + RUN_BINS, TRIAL + 2 * RUN_BINS)
    dry_stay = slice(STAY, STAY + RUN_BINS)
    wet_stay = slice(STAY + RUN_BINS, STAY + 2 * RUN_BINS)
    rates = [summary[..., WET] / np.maximum(summary[..., DAYS], 1.)]
    rates.extend(
        (summary[..., stayed].sum(axis=-1) + .2) / (summary[..., tries].sum(axis=-1) + .4)
        for stayed, tries in ((dry_stay, dry_index), (wet_stay, wet_index))
    )
    logits = []
    for rate in rates:
        p = rate.clip(.002, .998)
        logits.append(np.log(p / (1. - p)))
    average = summary[..., WET_EXCESS] / np.maximum(summary[..., WET], 1.)
    tail = rolling_tail(summary)
    return np.stack((*logits, np.log(1. + average), np.log(4. + summary[..., ROLL_PEAK]),
                     np.log(4. + tail)), axis=-1)


def rain_targets(tile):
    """Fit long-run weather, with same-period scenario contrasts included as evidence."""
    estimate = temperature_response(tile, past_blocks=HISTORY_BLOCKS)
    past = staged(tile, "history", "monthly")[0]
    archive = encode(blocks(past[-BLOCK * HISTORY_BLOCKS:]))
    observations = []
    for case in tile.training:
        values = staged(tile, case, "monthly")[0]
        observations.append(encode(blocks(values[FUTURE])))
    future = np.stack(observations)
    same = future - future.mean(axis=0, keepdims=True)
    shape = archive.shape[1:]
    stack = np.concatenate((archive, future.reshape(-1, *shape), same.reshape(-1, *shape)))
    return predict(estimate, stack, shape)


def sigmoid(value):
    return 1. / (1. + np.exp(-value.clip(-12., 12.)))


def rain_offsets(tile, baseline, blend):
    target = rain_targets(tile)
    measured = encode(baseline)
    actual, goal = sigmoid(measured[..., :3]), sigmoid(target[ANCHORS, ..., :3])
    rate = (goal - actual).mean(axis=0)
    level = .80 * rate + .10 * (np.roll(rate, 1, axis=0) + np.roll(rate, -1, axis=0))
    wet_probability = actual[..., 0].mean(axis=0)
    confidence = (wet_probability / .055).clip(.10, 1.)
    # A change in conditional persistence is a different effect from a change in
    # overall wetness. A soft map moves only days near the dry/wet boundary.
    occurrence = np.stack((level[..., 0] - .42 * level[..., 1],
                           level[..., 0] + .42 * level[..., 2]), axis=-1)
    occurrence *= (3.1 * confidence)[..., None]
    occurrence = occurrence.clip(-.24, .24)

    difference = target[ANCHORS, ..., 3:] - measured[..., 3:]
    mean = difference.mean(axis=0)
    signal = tile.state.projected[ANCHORS] - tile.state.projected[ANCHORS].mean()
    coefficient = np.einsum("t,tmijk->mijk", signal, difference) / (signal @ signal + .64)
    warming = tile.state.projected - tile.state.projected[ANCHORS].mean()
    long_run = mean + .48 * warming[:, None, None, None, None] * coefficient.clip(-.30, .30)
    regular = .8 * long_run + .10 * (np.roll(long_run, 1, axis=1) + np.roll(long_run, -1, axis=1))
    amount = (.56 * regular[..., 0]).clip(-.16, .16)
    storm = (.48 * (.65 * regular[..., 1] + .35 * regular[..., 2] - .55 * amount)).clip(-.18, .18)
    normal = rolling_tail(baseline).mean(axis=0).clip(3.)
    likelihood = np.broadcast_to(occurrence, (86, *occurrence.shape))
    coefficients = np.stack((likelihood[..., 0], likelihood[..., 1], amount * confidence, storm * confidence,
                             np.broadcast_to(normal, amount.shape)), axis=-1)
    months = coefficients.reshape(86 * 12, -1, coefficients.shape[-1]).astype(np.float32)
    day = blend.apply(months, slice(None))
    if not np.isfinite(day).all():
        raise ValueError("Non-finite daily rain coefficients")
    return np.ascontiguousarray(day.reshape(len(day), -1, day.shape[-1]))


@njit(cache=True)
def _shift(precip, parameters, scale_amount):
    people, dates, cells = precip.shape
    result = precip.copy()
    for member in range(people):
        for cell in range(cells):
            rolling = 0.
            previous = False
            for day in range(dates):
                value = float(precip[member, day, cell] * MM_PER_DAY)
                rolling += value
                if day >= 5:
                    rolling -= float(precip[member, day - 5, cell] * MM_PER_DAY)
                if day >= 365:
                    dry, wet, typical, intense, reference = parameters[day, cell]
                    lead = min(1., (day - 364) / 365.)
                    adjusted = value
                    taper = max(0., 1. - abs(value - 1.) / .76)
                    adjusted += lead * taper * (wet if previous else dry)
                    if adjusted > 1. and scale_amount:
                        event = min(1., max(0., (rolling / reference - .56) / .83))
                        adjusted = 1. + (adjusted - 1.) * np.exp(lead * (typical + intense * event))
                    if adjusted != value:
                        result[member, day, cell] = max(0., adjusted) / MM_PER_DAY
                previous = value >= 1.
    return result


def apply_rain(precip, parameters, mode):
    flattened = precip.reshape(*precip.shape[:2], -1)
    return _shift(flattened, parameters, mode == "wet-and-storm").reshape(precip.shape)
