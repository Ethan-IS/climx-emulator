"""Attribute the weak-pathway holdout error without altering any submission."""
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "improvement-v2"))
from native_inputs import WORK as DATA_WORK
from climx_analog import CLIMX_INDEX_COLUMNS, LAT, LON, rnNSE, score_indices, skill_summary, write_json


def load(path: Path) -> xr.Dataset:
    with xr.open_dataset(path) as data:
        return data[list(CLIMX_INDEX_COLUMNS)].fillna(0).load()


def log_source_transfers() -> dict:
    data = DATA_WORK / "data/native"
    official_sizes = {"ssp126": 33_149_273_169, "ssp585": 33_108_711_240}
    audit = {}
    for name, total in official_sizes.items():
        directory = data / f"{name}-public-parts-v2"
        main_files = tuple(data.glob(f"*train_{name}.nc"))
        files = list(directory.iterdir()) if directory.is_dir() else []
        completed = sum(p.stat().st_size for p in files if p.suffix == ".ok")
        resumable = sum(p.stat().st_size for p in files if p.suffix == ".part")
        interrupted = sum(p.stat().st_size for p in files if p.suffix == ".response")
        audit[name] = {"complete_netcdf": bool(main_files), "complete_chunk_bytes": completed,
                       "resumable_chunk_bytes": resumable, "interrupted_uncommitted_bytes": interrupted,
                       "official_bytes": total}
    return audit


def main() -> None:
    location = WORK / "improvement-v2/ssp126-hybrid-check"
    forecast = load(location / "lightweight_evaluation_indices.nc")
    truth = load(WORK / "improvement/lite-validation-16/ssp126_lite_truth_indices.nc")
    truth, forecast = xr.align(truth, forecast, join="exact")
    residual = forecast - truth
    offset = residual.mean("time")
    base = score_indices(truth, forecast)
    perfect_mean = score_indices(truth, forecast - offset)
    stored = json.loads((location/"run.json").read_text())["variant_scores"]
    for index, score in base.items():
        np.testing.assert_allclose(score, stored[index], rtol=0, atol=1e-10)
    ix = abs(truth.lat.values[:, None] - np.asarray(LAT)).argmin(axis=0)
    iy = abs(truth.lon.values[:, None] - np.asarray(LON)).argmin(axis=0)
    mask, latitudes = rnNSE._decode_mask()
    weights = np.cos(np.deg2rad(latitudes))[:, None]
    land_regions = np.unique(mask[mask >= 0])
    indices = {}
    for name in CLIMX_INDEX_COLUMNS:
        truth_var = truth[name].transpose("time", "lat", "lon").values.astype(np.float64).var(axis=0)
        mse = (residual[name].transpose("time","lat","lon").values.astype(np.float64) ** 2).mean(axis=0)
        bias_sq = offset[name].transpose("lat","lon").values.astype(np.float64) ** 2
        fraction = np.divide(bias_sq, mse, out=np.zeros_like(mse), where=mse > 1e-12)
        valid = truth_var[ix[:,None], iy] > 1e-6
        big_fraction = fraction[ix[:, None], iy].clip(0., 1.)
        region_weights = [weights * ((mask == region) & valid) for region in land_regions]
        area_share = np.mean([np.average(big_fraction, weights=w) for w in region_weights if w.sum() > 0])
        indices[name] = {"current": base[name], "perfect_mean_diagnostic": perfect_mean[name],
                         "perfect_mean_delta": perfect_mean[name] - base[name],
                         "mean_bias_share_of_mse_by_cell_weighted_by_region": float(area_share)}
    outcome = {"scenario":"ssp126", "diagnostic":"Offsets use held-out truth for error attribution only.",
               "base":skill_summary(base), "with_perfect_mean_diagnostic":skill_summary(perfect_mean),
               "indices":indices, "on_disk_transfer":log_source_transfers()}
    write_json(Path(sys.argv[1]), outcome)
    print(outcome["base"], outcome["with_perfect_mean_diagnostic"], flush=True)
    for name, numbers in sorted(indices.items(), key=lambda pair: pair[1]["perfect_mean_delta"],reverse=True):
        print(name, f'{numbers["current"]:+.5f} -> {numbers["perfect_mean_diagnostic"]:+.5f}',
              f'bias share {numbers["mean_bias_share_of_mse_by_cell_weighted_by_region"]:.1%}', flush=True)
    print(outcome["on_disk_transfer"], flush=True)


if __name__ == "__main__":
    main()
