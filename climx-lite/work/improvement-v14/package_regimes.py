"""Assemble and independently check a native V14 ClimX forecast."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from statistics import fmean

import numpy as np
import pyarrow.parquet as pq
import xarray as xr

from run_regimes import (
    CLIMX_INDEX_COLUMNS, COLUMNS, INDICES, MODES, PERIODS, TEST_SCENARIO, TRAIN_SCENARIOS, read, reference, tile_files,
)
from night_regimes import SPELL
from night_regimes_archive import WORK
from run_quantile import digest, record
from run_v7 import LAT, LON, verify_parquet, write_kaggle_submission_parquet
from package_v8 import verify_audit_rows

BASE = WORK.parent.parent / "outputs" / "ClimX-V13"
FILENAME = "submission_climx_native_v14.parquet"
SCENARIOS = dict(zip(TRAIN_SCENARIOS, ("SSP1-2.6", "SSP3-7.0", "SSP5-8.5"), strict=True))


def completed(verification, production, audit, mode):
    current = production["configuration"][TEST_SCENARIO]
    check = audit["configuration"][TEST_SCENARIO]
    rows = list(range(0, len(LAT), current["tile_size"]))
    if (current["train"] != list(TRAIN_SCENARIOS) or TEST_SCENARIO in current["regime_sources"]
            or current["members"] != 64 or current["tile_rows"] != rows or current["modes"] != [mode]
            or current["used_latitude_indices"] != list(range(len(LAT)))
            or current["longitude_indices"] != list(range(len(LON)))):
        raise ValueError("The native V14 output must cover every latitude and longitude")
    compare = ("night_training_sources", "cold_temperature_sources", "regime_sources", "model_sources",
               "new_sources", "input_v13_sha256", "members", "batch", "train", "target")
    if (any(current[key] != check[key] for key in compare) or mode not in check["modes"]
            or current["index_years_used"] == check["index_years_used"] or len(check["tile_rows"]) != 1
            or check["tile_rows"] != check["exact_replay_rows"]):
        raise ValueError("The independent daily replay differs from the selected model")
    if set(verification["folds"]) != set(TRAIN_SCENARIOS):
        raise ValueError("Expected all three training-scenario holdouts")
    for scenario, fold in verification["folds"].items():
        settings = verification["configuration"][scenario]
        if (scenario in settings["train"] or settings["members"] != 48 or mode not in settings["modes"]
                or fold["regions"] != 46 or fold["land_cells"] != 1746 or settings["new_sources"] != current["new_sources"]):
            raise ValueError(f"The validation run is incompatible for {scenario}")
    return current, check, rows


def compare_tables(new, previous, mode):
    candidate, old = pq.ParquetFile(new), pq.ParquetFile(previous)
    if (candidate.schema_arrow.remove_metadata() != old.schema_arrow.remove_metadata()
            or candidate.metadata.num_rows != old.metadata.num_rows):
        raise ValueError("The file schema differs from the verified V13 submission")
    counts = dict.fromkeys(CLIMX_INDEX_COLUMNS, 0)
    batches = zip(candidate.iter_batches(batch_size=131_072), old.iter_batches(batch_size=131_072), strict=True)
    for first, second in batches:
        ids = first.column(0).to_numpy()
        np.testing.assert_array_equal(ids, second.column(0).to_numpy())
        for i, name in enumerate(CLIMX_INDEX_COLUMNS, 1):
            changed = first.column(i).to_numpy() != second.column(i).to_numpy()
            if (name not in COLUMNS and changed.any()) or (changed & (ids < len(LAT) * len(LON))).any():
                raise ValueError(f"Unexpected input change for {name}")
            counts[name] += int(changed.sum())
    if counts["TR"] == 0 or (mode == SPELL and counts["TNn"] == 0):
        raise ValueError("The selected daily model did not affect the intended climate index")
    return counts


def report(path, verification, receipt, mode):
    description = "온난화 수준에 맞춰 월별 최저기온의 20°C 부근 분포를 학습하고 열대야 빈도를 일별 예측에서 보정했다."
    if mode == SPELL:
        description += " 한밤의 극저온과 3일 평균이 가장 낮은 한파를 따로 학습해 일별 최저기온에 반영했다."
    lines = ["# ClimX V14 검증", "", description + " [ClimX 공식 규정](https://ipl-uv.github.io/ClimX/#faq)", "",
             "## V13과 같은 보류 검증", "",
             "AR6 46개 권역의 원해상도 육지 격자 1,746곳에서 시나리오별로 48개 일별 실현값을 비교했다. "
             "표의 변화량은 V13 대비 공식 지표별 nNSE 차이이다.", ""]
    for begin, end in PERIODS:
        key = f"{begin}-{end}"
        lines.extend([f"### {begin}–{end}", "",
                      "| 보류 조건 | 서리일 | 열대야 | 가장 추운 밤 | 한파 지속일 | 전체 V13 | 전체 V14 | 전체 변화 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        rows = []
        for scenario in TRAIN_SCENARIOS:
            scores = verification["folds"][scenario]["scores"][key]
            before, after = scores["v13"], scores[mode]
            row = [*(after[name] - before[name] for name in INDICES), before["nNSE"], after["nNSE"],
                   after["nNSE"] - before["nNSE"]]
            rows.append(row)
            text = (f"{value:.6f}" if index in (4, 5) else f"{value:+.6f}" for index, value in enumerate(row))
            lines.append(f"| {SCENARIOS[scenario]} | " + " | ".join(text) + " |")
        average = (fmean(row[index] for row in rows) for index in range(7))
        text = (f"{value:.6f}" if index in (4, 5) else f"{value:+.6f}" for index, value in enumerate(average))
        lines.extend(["| 평균 | " + " | ".join(text) + " |", ""])
    lines.extend(["## SSP2-4.5 원해상도 파일", "",
                  f"{receipt['members']}개 일별 실현값으로 계산한 {receipt['rows']:,}행과 지표 15개의 형식과 값 범위를 검사했다. "
                  f"독립적으로 계산한 {receipt['independently_replayed_rows']:,}행이 파일과 일치했다.", "",
                  f"- [V14 제출 파일]({FILENAME})", "- [보류 검증 원본](V14-paired-validation.json)",
                  "- [파일 검증 원본](V14-file-verification.json)", ""])
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    args = p.parse_args()
    verification, production, audit = (read(path) for path in
                                       (args.validation, args.native / "run.json", args.audit / "run.json"))
    settings, check, rows = completed(verification, production, audit, args.mode)
    row = check["tile_rows"][0]
    tile = f"tile-{row:03d}"
    receipt = read(args.audit / f"{tile}-check.json")
    if not receipt["exact_v13_replay"] or receipt["index_years_used"] != check["index_years_used"]:
        raise ValueError("The V13 daily control did not replay in the independent verification")
    original = read(BASE / "V13-file-verification.json")
    v13 = BASE / original["filename"]
    if digest(v13) != original["sha256"]:
        raise ValueError("The V13 submission differs from its established hash")
    name = f"{tile}-{args.mode}.nc"
    with xr.open_dataset(args.audit / name) as verified, xr.open_dataset(args.native / name) as predicted:
        xr.testing.assert_equal(verified, predicted)
        audited = xr.merge([reference(TEST_SCENARIO, [row]).drop_vars(list(COLUMNS)), verified],
                           join="exact")[list(CLIMX_INDEX_COLUMNS)].load()
    daily_indices = tile_files(args.native, args.mode, rows)
    existing = reference(TEST_SCENARIO, rows).drop_vars(list(COLUMNS))
    estimate = xr.merge([existing, daily_indices], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    if dict(estimate.sizes) != {"time": 86, "lat": len(LAT), "lon": len(LON)}:
        raise ValueError("Unexpected grid geometry")
    np.testing.assert_array_equal(estimate.time.dt.year.values, np.arange(2015, 2101))
    np.testing.assert_allclose(estimate.lat.values, LAT, rtol=0., atol=1.e-5)
    np.testing.assert_allclose(estimate.lon.values, LON, rtol=0., atol=1.e-5)
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / FILENAME
    pending = output.with_suffix(".part.parquet")
    write_kaggle_submission_parquet(estimate, pending, compression="zstd")
    results = verify_parquet(pending)
    results.update(filename=FILENAME, target=TEST_SCENARIO, candidate=args.mode, members=settings["members"],
                   changed_rows_from_v13=compare_tables(pending, v13, args.mode),
                   independently_replayed_rows=verify_audit_rows(pending, audited, row),
                   v13_sha256=original["sha256"], validation_sha256=digest(args.validation), tiles=len(rows),
                   forecast_elapsed_seconds=production["elapsed_seconds"], sources=settings["new_sources"])
    pending.replace(output)
    record(args.out / "V14-file-verification.json", results)
    shutil.copy2(args.validation, args.out / "V14-paired-validation.json")
    report(args.out / "ClimX-V14-검증.md", verification, results, args.mode)
    print(f"{output} {results['rows']:,} rows {results['independently_replayed_rows']:,} replayed SHA-256 {results['sha256']}")


if __name__ == "__main__":
    main()
