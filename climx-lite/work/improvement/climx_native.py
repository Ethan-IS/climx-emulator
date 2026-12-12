"""Native-resolution ClimX forecasts using historical daily maps and fitted scenario response."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import logging
import multiprocessing
from pathlib import Path
import time

import h5py
import numpy as np
import pandas as pd
import xarray as xr

from annual_partitions import equivalent_annual_indices

from climx_analog import (
    CLIMX_INDEX_COLUMNS, LAT, LON, MULTIPLICATIVE_FLOORS, RELEASE, SEED, TEST_SCENARIO,
    TRAIN_SCENARIOS, VARIABLES, WORK, annual_indices, calendar_layout, fit_warming,
    indices_xclim, load_local, local_trends, official_file, rnNSE, skill_summary, upscale,
    write_json, write_kaggle_submission_parquet,
)

SCORED_DAILY_VARIABLES = ("tas", "tasmin", "tasmax", "pr")
REFERENCE_VARIABLES = ("tasmin", "tasmax", "pr")
NATIVE_HISTORY_YEARS = np.arange(1983, 2014)
HOLDOUT = "ssp370"
HISTORICAL_SUFFIX = "hist_train_1932_2014"
CHUNK_DAYS = 120
DEFAULT_CACHE = WORK / "data/native/cache"
DEFAULT_ENSEMBLE = 12

@dataclass(frozen=True)
class Tile:
    cache: Path
    weights: Path
    out: Path
    target: str
    latitude_indices: tuple[int, ...]
    longitude_indices: tuple[int, ...]
    sparse_start: int
    validation: bool
    member_batch: int
    precipitation_scale: float

def array_metadata(path: Path) -> tuple[np.ndarray, np.ndarray, xr.DataArray]:
    with xr.open_dataset(path) as ds:
        return ds.lat.values, ds.lon.values, ds.time.load()

def training_analog_years(ensemble: int) -> list[int]:
    generator = np.random.default_rng(SEED)
    return [int(generator.choice(group)) for group in np.array_split(NATIVE_HISTORY_YEARS, ensemble)]

def day_bounds(coordinate: xr.DataArray, first_year: int, last_year: int) -> tuple[int, int]:
    years = coordinate.dt.year.values
    indices = np.flatnonzero((years >= first_year) & (years <= last_year))
    if not len(indices) or not np.array_equal(np.unique(years[indices]), np.arange(first_year, last_year + 1)):
        raise ValueError(f"No continuous source time span over {first_year}–{last_year}")
    return int(indices[0]), int(indices[-1] + 1)

def as_daily_hdf5(dataset: h5py.File, name: str) -> h5py.Dataset:
    array = dataset[name]
    if array.ndim != 4 or array.shape[0] != 1 or array.dtype != np.float32:
        raise ValueError(f"Unexpected storage layout for {name}: {array.shape}, {array.dtype}")
    if "scale_factor" in array.attrs or "add_offset" in array.attrs:
        raise ValueError(f"{name} needs CF decoding")
    return array

def write_native_reference(source: Path, cache: Path, ensemble: int) -> dict:
    manifest_path = cache / "reference.json"
    analog_years = training_analog_years(ensemble)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["dataset_revision"] == RELEASE and manifest["analog_years"] == analog_years:
            return manifest
    started = time.perf_counter()
    latitude, longitude, historical_time = array_metadata(source)
    np.testing.assert_allclose(latitude, LAT, rtol=0, atol=1e-5)
    np.testing.assert_allclose(longitude, LON, rtol=0, atol=1e-5)
    reference_start, reference_end = day_bounds(historical_time, 1961, 1990)
    reference_dates = xr.date_range(
        "1961-01-01 12:00:00", periods=reference_end - reference_start, freq="D",
        calendar="noleap", use_cftime=True,
    )
    np.testing.assert_array_equal(historical_time.values[reference_start:reference_end], reference_dates.values)
    donor_ranges = [day_bounds(historical_time, year, year) for year in analog_years]
    if any(stop - start != 365 for start, stop in donor_ranges):
        raise ValueError("Every selected analog year must contain 365 days")

    with h5py.File(source, rdcc_nbytes=128 * 1024 * 1024) as dataset:
        shape = (len(latitude), len(longitude))
        for name in VARIABLES:
            variable_start = time.perf_counter()
            array = as_daily_hdf5(dataset, name)
            output = np.lib.format.open_memmap(cache / f"analog_{name}.npy", mode="w+", dtype=np.float32,
                                               shape=(ensemble, 365, *shape))
            for member, (start, stop) in enumerate(donor_ranges):
                output[member, ...] = array[0, start:stop]
            output.flush()
            del output

            if name in REFERENCE_VARIABLES:
                reference = np.lib.format.open_memmap(
                    cache / f"history_{name}.npy", mode="w+", dtype=np.float32,
                    shape=(reference_end - reference_start, *shape),
                )
                for start in range(reference_start, reference_end, CHUNK_DAYS):
                    stop = min(start + CHUNK_DAYS, reference_end)
                    reference[start - reference_start:stop - reference_start] = array[0, start:stop]
                reference.flush()
                del reference
            logging.info("Cached %s native reference and donor fields in %.2fs", name, time.perf_counter() - variable_start)

    manifest = {
        "dataset_revision": RELEASE, "history_file": source.name, "analog_years": analog_years,
        "latitude": latitude.tolist(), "longitude": longitude.tolist(), "baseline_period": [1961, 1990],
        "reference_time_size": reference_end - reference_start, "preparation_seconds": time.perf_counter() - started,
    }
    write_json(manifest_path, manifest)
    return manifest

def prepare_holdout(source: Path, cache: Path, latitude_indices: np.ndarray, longitude_indices: np.ndarray) -> xr.DataArray:
    file_tag = f"{HOLDOUT}-{len(latitude_indices)}x{len(longitude_indices)}"
    stamp = cache / f"{file_tag}.json"
    latitude, longitude, calendar = array_metadata(source)
    np.testing.assert_allclose(latitude, LAT, rtol=0, atol=1e-5)
    np.testing.assert_allclose(longitude, LON, rtol=0, atol=1e-5)
    dimensions = [latitude_indices.tolist(), longitude_indices.tolist()]
    if stamp.is_file() and json.loads(stamp.read_text())["indices"] == dimensions:
        return calendar
    started = time.perf_counter()
    with h5py.File(source, rdcc_nbytes=128 * 1024 * 1024) as dataset:
        for name in SCORED_DAILY_VARIABLES:
            raw = as_daily_hdf5(dataset, name)
            sampled = np.lib.format.open_memmap(
                cache / f"{file_tag}_{name}.npy", mode="w+", dtype=np.float32,
                shape=(len(calendar), len(latitude_indices), len(longitude_indices)),
            )
            for start in range(0, len(calendar), CHUNK_DAYS):
                stop = min(start + CHUNK_DAYS, len(calendar))
                block = raw[0, start:stop]
                sampled[start:stop] = block[:, latitude_indices[:, None], longitude_indices]
            sampled.flush()
            del sampled
            logging.info("Sampled held-out native %s", name)
    write_json(stamp, {"indices": dimensions, "seconds": time.perf_counter() - started})
    return calendar

def interpolate_response(response: np.ndarray, coarse: xr.Dataset, reference: dict) -> np.ndarray:
    coarse_response = xr.DataArray(
        response, dims=("month", "lat", "lon", "variable"), coords={"lat": coarse.lat, "lon": coarse.lon},
    ).sortby("lat").sortby("lon")
    west = coarse_response.isel(lon=[-1]).assign_coords(lon=coarse_response.lon.values[[-1]] - 360)
    east = coarse_response.isel(lon=[0]).assign_coords(lon=coarse_response.lon.values[[0]] + 360)
    periodic = xr.concat((west, coarse_response, east), dim="lon")
    latitude = np.asarray(reference["latitude"])
    clipped_latitude = latitude.clip(coarse.lat.values.min(), coarse.lat.values.max())
    native = periodic.interp(lat=clipped_latitude, lon=reference["longitude"], method="linear")
    if not np.isfinite(native.values).all():
        raise ValueError("Native monthly response contains non-finite values")
    return native.values.astype(np.float32)

def tile_arrays(tile: Tile, name: str, prefix: str) -> np.ndarray:
    mapped = np.load(tile.cache / f"{prefix}_{name}.npy", mmap_mode="r")
    return np.asarray(mapped[..., np.asarray(tile.latitude_indices)[:, None], np.asarray(tile.longitude_indices)])

def make_history_tile(tile: Tile, latitude: np.ndarray, longitude: np.ndarray, num_days: int) -> xr.Dataset:
    calendar = xr.date_range("1961-01-01 12:00:00", periods=num_days, freq="D", calendar="noleap", use_cftime=True)
    return xr.Dataset(
        {name: (("time", "lat", "lon"), tile_arrays(tile, name, "history")) for name in REFERENCE_VARIABLES},
        coords={"time": calendar, "lat": latitude, "lon": longitude},
    )

def annual_by_batches(
    tile: Tile, calendar: xr.DataArray, historical: xr.Dataset, latitude: np.ndarray, longitude: np.ndarray,
    weights: dict[str, np.ndarray], assignments: np.ndarray,
) -> tuple[xr.Dataset, float]:
    years, days, months = calendar_layout(calendar)
    ensemble = assignments.shape[1]
    projection = weights["target_warming"][years]
    fields = {name: tile_arrays(tile, name, "analog") for name in VARIABLES}
    slopes = weights["slopes"][:, np.asarray(tile.latitude_indices)[:, None], np.asarray(tile.longitude_indices), :]
    dimensions = ("realization", "time", "lat", "lon")
    accumulated = None
    peak_pr = 0.0
    for first in range(0, ensemble, tile.member_batch):
        last = min(first + tile.member_batch, ensemble)
        selected = assignments[years, first:last].T
        changes = (projection[None, :] - weights["donor_warming"][selected]).astype(np.float32)
        daily = xr.Dataset(coords={"time": calendar.values, "lat": latitude, "lon": longitude})
        for index, name in enumerate(VARIABLES):
            weather = fields[name][selected, days[None, :]]
            trend = changes[:, :, None, None] * slopes[months, :, :, index][None, :, :, :]
            if name in MULTIPLICATIVE_FLOORS:
                if name == "pr":
                    trend *= tile.precipitation_scale
                np.clip(trend, -1, 1, out=trend)
                np.exp(trend, out=trend)
                weather *= trend
                np.maximum(weather, 0, out=weather)
            else:
                weather += trend
            if not np.isfinite(weather).all():
                raise ArithmeticError(f"Non-finite daily values on {name}")
            if name in SCORED_DAILY_VARIABLES:
                daily[name] = (dimensions, weather)
            del weather, trend
        daily["tasmin"] = xr.apply_ufunc(np.minimum, daily.tasmin, daily.tas)
        daily["tasmax"] = xr.apply_ufunc(np.maximum, daily.tasmax, daily.tas)
        peak_pr = max(peak_pr, float(daily.pr.max().item()) * 86400.0)
        annual = equivalent_annual_indices(daily, historical, group_years=85)
        missing = int(annual.to_array().isnull().sum().item())
        if missing:
            logging.warning("Tile %s: %d undefined official index values receive the writer's zero convention",
                            tile.latitude_indices[0], missing)
        summed = annual.fillna(0).astype(np.float64).sum(dim="realization")
        accumulated = summed if accumulated is None else accumulated + summed
    return (accumulated / ensemble).astype(np.float32), peak_pr

def build_tile(tile: Tile) -> dict:
    started = time.perf_counter()
    stem = f"native-{tile.latitude_indices[0]:03d}"
    result_path, truth_path = tile.out / f"{stem}.nc", tile.out / f"{stem}-truth.nc"
    status_path = tile.out / f"{stem}.json"
    if status_path.exists() and result_path.exists() and (not tile.validation or truth_path.exists()):
        return json.loads(status_path.read_text())
    # The upstream index cache is keyed by Dataset identity, so each tile starts with an empty cache.
    indices_xclim._PERCENTILE_CACHE.clear()
    reference = json.loads((tile.cache / "reference.json").read_text())
    lat = np.asarray(reference["latitude"])[list(tile.latitude_indices)]
    lon = np.asarray(reference["longitude"])[list(tile.longitude_indices)]
    with np.load(tile.weights) as contents:
        weights = {name: contents[name] for name in contents.files}
    calendar = xr.DataArray(
        xr.date_range("2015-01-01 12:00:00", periods=int(weights["calendar_length"]), freq="D",
                      calendar="noleap", use_cftime=True), dims="time",
    )
    historical = make_history_tile(tile, lat, lon, reference["reference_time_size"])
    prediction, peak = annual_by_batches(tile, calendar, historical, lat, lon, weights, weights["assignments"])
    prediction.to_netcdf(result_path)
    if tile.validation:
        tag = str(weights["holdout_cache_tag"])
        length = len(tile.latitude_indices)
        fields = {
            name: np.asarray(np.load(tile.cache / f"{tag}_{name}.npy", mmap_mode="r")[
                :, tile.sparse_start:tile.sparse_start + length, :
            ])
            for name in SCORED_DAILY_VARIABLES
        }
        heldout_daily = xr.Dataset(
            {name: (("time", "lat", "lon"), field) for name, field in fields.items()},
            coords={"time": calendar.values, "lat": lat, "lon": lon},
        )
        annual_indices(heldout_daily, historical).to_netcdf(truth_path)
    entry = {"name": stem, "latitude_cells": len(lat), "seconds": time.perf_counter() - started,
             "peak_mm_per_day": peak}
    write_json(status_path, entry)
    return entry

def make_weights(data, reference: dict, target: str, training: tuple[str, ...], path: Path, holdout_tag: str) -> None:
    warming = fit_warming(data, training)
    coarse = local_trends(data, training, warming)
    native = interpolate_response(coarse, data.daily[training[0]], reference)
    donor_years = np.asarray(reference["analog_years"])
    first_year = int(data.history_forcings.time_year.dt.year.values[0])
    generator = np.random.default_rng(SEED)
    assignments = np.stack([generator.permutation(len(donor_years)) for _ in range(86)])
    np.savez_compressed(
        path, slopes=native, target_warming=warming[target], donor_warming=warming["historical"][donor_years - first_year],
        donor_years=donor_years, assignments=assignments,
        calendar_length=data.inputs[target].sizes["time"], holdout_cache_tag=holdout_tag,
    )

def merge_tiles(path: Path, suffix: str) -> xr.Dataset:
    targets = sorted(p for p in path.glob("native-*.nc") if p.name.endswith(suffix))
    if suffix == ".nc":
        targets = [p for p in targets if not p.name.endswith("-truth.nc")]
    arrays = []
    for file in targets:
        with xr.open_dataset(file) as data:
            arrays.append(data.load())
    return xr.concat(arrays, dim="lat").sortby("lat")

def sampled_score(truth: xr.Dataset, model: xr.Dataset, latitude_indices: np.ndarray, longitude_indices: np.ndarray) -> dict:
    truth, model = xr.align(truth, model, join="exact")
    scores = {}
    for name in CLIMX_INDEX_COLUMNS:
        observed = np.zeros((truth.sizes["time"], len(LAT), len(LON)), dtype=np.float32)
        expected = np.zeros_like(observed)
        observed[:, latitude_indices[:, None], longitude_indices] = truth[name].transpose("time", "lat", "lon").fillna(0).values
        expected[:, latitude_indices[:, None], longitude_indices] = model[name].transpose("time", "lat", "lon").fillna(0).values
        scores[name] = rnNSE.score(pd.DataFrame({name: observed.ravel()}), pd.DataFrame({name: expected.ravel()}), "row_id")
    scores["nNSE"] = float(np.mean(list(scores.values())))
    return scores

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["stage", "validate", "submit"])
    parser.add_argument("--native", type=Path, default=WORK / "data/native")
    parser.add_argument("--lite", type=Path, default=WORK / "data/lite")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ensemble", type=int, default=DEFAULT_ENSEMBLE)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tile", type=int, default=2)
    parser.add_argument("--sample-step", type=int, default=8)
    parser.add_argument("--precipitation-scale", type=float, default=0.65)
    parser.add_argument("--lite-holdout-indices", type=Path)
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    if not 3 <= args.ensemble <= len(NATIVE_HISTORY_YEARS):
        parser.error("Ensemble size exceeds the eligible years")
    started = time.perf_counter()
    reference = write_native_reference(official_file(args.native, HISTORICAL_SUFFIX), args.cache, args.ensemble)
    if args.mode == "stage":
        logging.info("Native reference available (%.2fs)", time.perf_counter() - started)
        return

    validation = args.mode == "validate"
    target = HOLDOUT if validation else TEST_SCENARIO
    training = tuple(name for name in TRAIN_SCENARIOS if name != target)
    if validation:
        lat_positions = np.arange(1, len(LAT), args.sample_step)
        lon_positions = np.arange(2, len(LON), args.sample_step)
        holdout_calendar = prepare_holdout(
            official_file(args.native, f"train_{target}"), args.cache, lat_positions, lon_positions,
        )
    else:
        lat_positions, lon_positions = np.arange(len(LAT)), np.arange(len(LON))

    data = load_local(args.lite)
    target_calendar = data.inputs[target].time.values
    tile_calendar = xr.date_range(
        "2015-01-01 12:00:00", periods=len(target_calendar), freq="D",
        calendar="noleap", use_cftime=True,
    )
    np.testing.assert_array_equal(target_calendar, tile_calendar.values)
    if validation:
        np.testing.assert_array_equal(target_calendar, holdout_calendar.values)
    weights = args.out / f"{target}_parameters.npz"
    holdout_tag = f"{HOLDOUT}-{len(lat_positions)}x{len(lon_positions)}"
    make_weights(data, reference, target, training, weights, holdout_tag)
    del data
    signature = {
        "dataset_revision": RELEASE, "target": target, "training_scenarios": list(training),
        "ensemble": args.ensemble, "seed": SEED, "latitude": lat_positions.tolist(), "longitude": lon_positions.tolist(),
        "tile": args.tile, "precipitation_scale": args.precipitation_scale,
    }
    marker = args.out / "tile-configuration.json"
    if marker.is_file() and json.loads(marker.read_text()) != signature:
        raise ValueError("Tile cache parameters changed. Use a new output directory.")
    write_json(marker, signature)

    jobs = [
        Tile(args.cache, weights, args.out, target, tuple(lat_positions[start:start + args.tile]),
             tuple(lon_positions), start, validation, args.batch, args.precipitation_scale)
        for start in range(0, len(lat_positions), args.tile)
    ]
    compute_start = time.perf_counter()
    peaks = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, result in enumerate(pool.map(build_tile, jobs), start=1):
            peaks.append(result["peak_mm_per_day"])
            if i % 4 == 0 or i == len(jobs):
                logging.info("%s %d/%d tiles, last %.1fs, elapsed %.1fs", target, i, len(jobs),
                             result["seconds"], time.perf_counter() - compute_start)

    result = merge_tiles(args.out, ".nc")
    np.testing.assert_array_equal(result.time.dt.year.values, np.arange(2015, 2101))
    record = {"elapsed_seconds": time.perf_counter() - started, "compute_seconds": time.perf_counter() - compute_start,
              "peak_mm_per_day": max(peaks), "configuration": signature}
    if validation:
        true_indices = merge_tiles(args.out, "-truth.nc")
        record["native"] = sampled_score(true_indices, result, lat_positions, lon_positions)
        if args.lite_holdout_indices is not None:
            with xr.open_dataset(args.lite_holdout_indices) as lite_indices:
                comparison = upscale(lite_indices).isel(lat=lat_positions, lon=lon_positions)
                comparison = comparison.assign_coords(lat=true_indices.lat.values, lon=true_indices.lon.values)
                record["upsampled_lite"] = sampled_score(true_indices, comparison, lat_positions, lon_positions)
                logging.info("Validation upsampled lite %s", skill_summary(record["upsampled_lite"]))
        region_mask, _ = rnNSE._decode_mask()
        record["land_regions_sampled"] = len(np.unique(region_mask[lat_positions[:, None], lon_positions][
            region_mask[lat_positions[:, None], lon_positions] >= 0]))
        logging.info("Validation native %s", skill_summary(record["native"]))
    else:
        if dict(result.sizes) != dict(time=86, lat=192, lon=288):
            raise ValueError(f"Unexpected submission size {dict(result.sizes)}")
        export_start = time.perf_counter()
        written = write_kaggle_submission_parquet(
            result, args.out / "submission_climx_native_analog.parquet", compression="zstd",
        )
        record["file_size"] = written.stat().st_size
        record["export_seconds"] = time.perf_counter() - export_start
        record["elapsed_seconds"] = time.perf_counter() - started
    write_json(args.out / f"{target}_run.json", record)
    logging.info("Complete in %.2fs", time.perf_counter() - started)

if __name__ == "__main__":
    main()
