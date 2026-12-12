"""Regenerate the README figures. Native files are optional and stay outside Git."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORT = ROOT / "outputs/ClimX-V19"
INK, WHITE, DIM = "#081829", "#f4f8fc", "#acc3d4"
MINT, CORAL = "#53e0c2", "#ff966f"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(path, sha):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Unexpected input checksum for {path.name}")


def canvas(height):
    return Figure(figsize=(12, height), dpi=160, facecolor=INK)


def temperature_map(path, lat, lon, proof):
    """Plot 20 annual TXx fields averaged after ensemble aggregation, in °C."""
    import pyarrow.parquet as pq
    from pyproj import Proj

    verify(path, proof["sha256"])
    data = pq.read_table(path, columns=["row_id", "TXx"])
    np.testing.assert_array_equal(data["row_id"].to_numpy(), np.arange(86 * 192 * 288))
    txx = data["TXx"].to_numpy().reshape(86, 192, 288)
    years = np.arange(2015, 2101)
    mean = txx[(years >= 2080) & (years <= 2099)].mean(0, dtype=np.float64) - 273.15
    if not (np.isfinite(mean).all() and mean.min() >= -25 and mean.max() <= 55):
        raise ValueError("TXx outside color scale")

    # Split the cell centered on 180° at the edge of the Equal Earth map.
    x = np.r_[np.asarray(lon[144:]) - 360, lon[:145]]
    y = np.asarray(lat)
    x_edges = np.r_[-180, (x[1:] + x[:-1]) / 2, 180]
    y_edges = np.r_[-90, (y[1:] + y[:-1]) / 2, 90]
    field = np.c_[mean[:, 144:], mean[:, :145]]
    project = Proj(proj="eqearth", ellps="WGS84")
    palette = mpl.colors.LinearSegmentedColormap.from_list("annual_max", [
        ((c + 25) / 80, color) for c, color in [
            (-25, "#af96ed"), (-10, "#576bd1"), (0, "#2851ac"), (14, "#117ab2"),
            (24, "#19aeae"), (29, "#70dbb1"), (32, "#e1e89b"), (35, "#ffd472"),
            (39, "#ff9247"), (44, "#ff594d"), (50, "#cb2755"), (55, "#70184c"),
        ]
    ])
    fig = canvas(4.35)
    ax = fig.add_axes([.315, .04, .667, .92])
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.margins(0)
    ax.pcolormesh(*project(*np.meshgrid(x_edges, y_edges)), field, shading="flat",
                  cmap=palette, vmin=-25, vmax=55, rasterized=True)
    for meridian in range(-180, 181, 30):
        ax.plot(*project(np.full(181, float(meridian)), np.arange(-90., 91.)),
                color="white", alpha=.2, lw=.45)
    for parallel in range(-60, 61, 30):
        ax.plot(*project(np.arange(-180., 181.), np.full(361, float(parallel))),
                color="white", alpha=.25, lw=.45)
    left = .035
    fig.text(left, .82, "V19   /   SSP2-4.5", color=MINT, fontsize=14, weight="bold", family="monospace")
    fig.text(left, .69, "Hottest day\nof the year", va="top", color=WHITE,
             weight="bold", fontsize=28, linespacing=1.09)
    fig.text(left, .355, "2080–2099 mean TXx", color=WHITE, fontsize=15)
    strip = fig.add_axes([left, .217, .24, .032])
    strip.imshow(np.linspace(-25, 55, 512)[None, :], extent=(-25, 55, 0, 1),
                 aspect="auto", cmap=palette)
    strip.set_yticks([])
    strip.spines[:].set_visible(False)
    strip.set_xticks([-25, 0, 25, 55], ["−25", "0", "25", "55 °C"])
    strip.tick_params(axis="x", length=4, colors=DIM, labelsize=12, pad=5)
    fig.savefig(HERE / "v19-txx.png")


def skill_chart(validation, columns):
    """Show all 15 paired changes under the two end-year conventions."""
    periods = validation["summary"]
    first, second = (
        np.array([periods[key]["delta"][name] for name in columns])
        for key in ("2015-2100", "2015-2099")
    )
    if min(first.min(), second.min()) < -.00138 or max(first.max(), second.max()) > .00366:
        raise ValueError("New index deltas would be clipped")
    fig = canvas(5.5)
    fig.text(.04, .895, "96 vs. 64 ensemble members", color=WHITE,
             weight="bold", fontsize=21)
    fig.text(.04, .819, "Change in nNSE averaged over three held-out scenarios",
             color=DIM, fontsize=13)
    ax = fig.add_axes([.141, .12, .806, .626])
    ax.set_facecolor(INK)
    ax.spines[:].set_visible(False)
    order = np.arange(len(columns))
    ax.axhspan(8.5, 14.55, color="#11283b")
    ax.axhline(8.5, color="#385064", lw=.7)
    ax.set_xlim(-.00138, .00366)
    ax.set_ylim(14.7, -.7)
    ax.set_xticks(np.arange(-1, 4) / 1000, ["−0.001", "0", "+0.001", "+0.002", "+0.003"])
    ax.set_yticks(order, columns)
    ax.tick_params(length=0, labelcolor=WHITE, labelsize=12, pad=10)
    ax.xaxis.grid(color="#607d92", alpha=.38, linestyle="--", lw=.65)
    ax.axvline(0, lw=1, color=DIM)
    ax.barh(order, first, height=.46, color=MINT, zorder=2)
    ax.scatter(second, order, s=43, color=CORAL, edgecolor=INK, linewidth=.8,
               marker="D", zorder=3)
    fig.text(.784, .902, "▬  2015–2100", color=MINT, fontsize=13, weight="bold")
    fig.text(.784, .819, "◆  2015–2099", color=CORAL, fontsize=13, weight="bold")
    ax.text(.00286, 0, "Temperature", color=DIM, fontsize=12, ha="right", va="center")
    ax.text(.00286, 9.68, "Precipitation", color=DIM, fontsize=12, ha="right", va="center")
    fig.savefig(HERE / "v19-skill.png")


def calendar_check(work, scorer, lat, lon):
    """Use the same grid and ground-truth variance test as the holdout scorer."""
    import xarray as xr

    mask, _ = scorer._decode_mask()
    rows = {}
    for case in ("ssp126", "ssp370", "ssp585"):
        cfg = read(ROOT / "records/v19/paired" / case / "96/configuration.json")
        land = mask[np.ix_(cfg["latitude"], cfg["longitude"])] >= 0
        folder = work / ("improvement-v9/reference-ssp585" if case == "ssp585"
                         else "improvement-v4/native-" + case)
        fields = []
        for start in cfg["rows"]:
            with xr.open_dataset(folder / f"tile-{start:03d}-truth.nc") as tile:
                idx = cfg["latitude"][start:start + cfg["tile_size"]]
                np.testing.assert_allclose(tile.lat, np.asarray(lat)[idx], atol=1e-5)
                np.testing.assert_allclose(tile.lon, np.asarray(lon)[cfg["longitude"]], atol=1e-5)
                np.testing.assert_array_equal(tile.time.dt.year, np.arange(2015, 2101))
                fields.append(tile.GSL.transpose("time", "lat", "lon").fillna(0).values)
        values = np.concatenate(fields, axis=1)[:, land].astype(np.float64)
        before = values[:-1].var(0) > scorer._VAR_EPS_SQ
        after = values.var(0) > scorer._VAR_EPS_SQ
        added = after & ~before
        short = (values[:-1] == 365).all(0) & (values[-1] == 364)
        rows[case] = dict(land_cells=int(land.sum()), eligible_to_2099=int(before.sum()),
                          eligible_to_2100=int(after.sum()), newly_eligible=int(added.sum()),
                          newly_eligible_365_to_364=int((added & short).sum()))
    result = {"index": "GSL", "start_year": 2015, "variance_threshold": scorer._VAR_EPS_SQ,
              "folds": rows}
    (HERE / "calendar.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, help="Also rebuild the map and GSL counts")
    args = parser.parse_args()
    proof = read(REPORT / "V19-file-verification.json")
    paired = REPORT / "V19-paired-validation.json"
    verify(paired, proof["paired_validation_sha256"])
    skill_chart(read(paired), proof["index_columns"])
    if args.cache_root:
        work = args.cache_root.resolve() / "climx-lite/work"
        for name, sha in proof["model_sources"].items():
            if name.startswith("upstream/"):
                verify(work / name, sha)
        sys.path.insert(0, str(work / "upstream"))
        import rnNSE
        from src.utils.original_data_values import LAT, LON

        temperature_map(args.cache_root / "outputs/ClimX-V19" / proof["filename"], LAT, LON, proof)
        calendar_check(work, rnNSE, LAT, LON)


if __name__ == "__main__":
    main()
