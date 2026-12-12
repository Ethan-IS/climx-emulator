"""Package the selected native V13 forecast and check it against V12."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from statistics import fmean

import numpy as np
import pyarrow.parquet as pq
import xarray as xr

from run_quantile import WORK, baseline, digest, record
from night_targets import WITH_EXTREMES
from run_night_v13 import COLD_MODES, COLUMNS, MODES, PERIODS, REQUESTED
from run_v11 import CLIMX_INDEX_COLUMNS, TEST_SCENARIO, TRAIN_SCENARIOS, read, tile_files
from run_v7 import LAT, LON, verify_parquet, write_kaggle_submission_parquet
from package_v8 import verify_audit_rows

PREVIOUS = WORK.parent.parent / "outputs" / "ClimX-V12"
FILENAME = "submission_climx_native_v13.parquet"
LABELS = {"FD": "서리일", "TR": "열대야", "TNn": "가장 추운 밤", "CSDI": "한파 지속일", "nNSE": "전체"}
NAMES = dict(zip(TRAIN_SCENARIOS, ("SSP1-2.6", "SSP3-7.0", "SSP5-8.5"), strict=True))


def check_runs(validation, production, audit, mode):
    config = production["configuration"][TEST_SCENARIO]
    replay = audit["configuration"][TEST_SCENARIO]
    rows = list(range(0, len(LAT), config["tile_size"]))
    if (config["train"] != list(TRAIN_SCENARIOS) or config["members"] != 64 or config["modes"] != [mode]
            or config["tile_rows"] != rows or config["used_latitude_indices"] != list(range(len(LAT)))
            or config["longitude_indices"] != list(range(len(LON))) or TEST_SCENARIO in config["night_training_sources"]):
        raise ValueError("The complete SSP2-4.5 simulation is required")
    comparable = ("target", "train", "members", "batch", "night_training_sources", "cold_temperature_sources",
                  "model_sources", "input_v12_sha256")
    if (any(replay[name] != config[name] for name in comparable)
            or replay["index_years_used"] == config["index_years_used"]
            or mode not in replay["modes"] or len(replay["tile_rows"]) != 1
            or replay["exact_replay_rows"] != replay["tile_rows"]):
        raise ValueError("The independent annual-index replay does not match the forecast")
    if set(validation["folds"]) != set(TRAIN_SCENARIOS):
        raise ValueError("All three paired validation folds are required")
    for case, value in validation["folds"].items():
        train = validation["configuration"][case]
        if (train["model_sources"] != config["model_sources"] or train["members"] != 48 or case in train["train"]
                or mode not in train["modes"] or value["regions"] != 46 or value["land_cells"] != 1746):
            raise ValueError(f"Unexpected validation model or split for {case}")
    return config, replay, rows


def match_previous(candidate, previous):
    first, second = pq.ParquetFile(candidate), pq.ParquetFile(previous)
    if (first.schema_arrow.remove_metadata() != second.schema_arrow.remove_metadata()
            or first.metadata.num_rows != second.metadata.num_rows):
        raise ValueError("Unexpected Kaggle schema or row count")
    changed = dict.fromkeys(CLIMX_INDEX_COLUMNS, 0)
    batches = zip(first.iter_batches(batch_size=131_072), second.iter_batches(batch_size=131_072), strict=True)
    for new, old in batches:
        ids = new.column(0).to_numpy()
        np.testing.assert_array_equal(ids, old.column(0).to_numpy())
        for i, name in enumerate(CLIMX_INDEX_COLUMNS, 1):
            moved = new.column(i).to_numpy() != old.column(i).to_numpy()
            if (name not in COLUMNS and moved.any()) or (moved & (ids < len(LAT) * len(LON))).any():
                raise ValueError(f"Unexpected change to the shared daily branch for {name}")
            changed[name] += int(moved.sum())
    if min(changed[name] for name in REQUESTED) <= 0:
        raise ValueError("All three requested minimum-temperature indices must reflect the daily correction")
    return changed


def write_report(path, data, validation, selected):
    folds = validation["folds"]
    method = ("일별 최저기온의 장기 평균 편향과 온난화에 따른 편향 변화를 보정했다. "
              "5년 단위로 집계한 공식 학습 자료에서 지역·월별 온난화 반응을 학습했다. ")
    if selected == WITH_EXTREMES or selected in COLD_MODES:
        method += "서리·열대야 문턱 부근과 추운 날의 최저기온도 함께 보정했다. "
    if selected in COLD_MODES:
        method += "월평균 편향과 월별 가장 추운 밤의 편향을 따로 추정해 일별 예측에 반영했다. "
    lines = ["# ClimX V13 검증", "", method + "일별 값으로 공식 지표를 계산하고 실현값을 같은 비중으로 평균했다. "
             "[ClimX 공식 규정](https://ipl-uv.github.io/ClimX/#faq)", "",
             "## V12와 같은 세 보류 조건", "",
             "원해상도 육지 격자 1,746곳과 AR6 권역 46곳에서 시나리오별 48개 일별 실현값을 비교했다. "
             "보류 시나리오의 기온은 학습에서 제외했다. 아래 변화량은 지역별 nNSE의 차이다.", ""]
    for start, end in PERIODS:
        period = f"{start}-{end}"
        lines.extend([f"### {start}–{end}", "",
                      "| 조건 | 서리일 FD | 열대야 TR | 가장 추운 밤 TNn | 전체 V12 | 전체 V13 | 전체 변화 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        panels = []
        for case in TRAIN_SCENARIOS:
            before = folds[case]["scores"][period]["v12"]
            after = folds[case]["scores"][period][selected]
            numbers = [*(after[name] - before[name] for name in REQUESTED), before["nNSE"], after["nNSE"],
                       after["nNSE"] - before["nNSE"]]
            panels.append(numbers)
            columns = [f"{n:+.6f}" if i in (0, 1, 2, 5) else f"{n:.6f}" for i, n in enumerate(numbers)]
            lines.append(f"| {NAMES[case]} | " + " | ".join(columns) + " |")
        average = [fmean(row[i] for row in panels) for i in range(6)]
        columns = [f"{n:+.6f}" if i in (0, 1, 2, 5) else f"{n:.6f}" for i, n in enumerate(average)]
        lines.extend(["| 평균 | " + " | ".join(columns) + " |", ""])
    lines.extend(["## 일별 최저기온에서 측정한 장기 편향", "",
                  "| 항목 | V12 | V13 | 변화 |", "|---|---:|---:|---:|"])
    for metric, label in (("climatology_rmse_kelvin", "월별 장기 평균 RMSE (°C)"),
                          ("warming_rmse_kelvin_per_decade", "월별 온난화 추세 RMSE (°C/10년)")):
        before = fmean(fold["monthly_daily_minimum_temperature"]["v12"][metric] for fold in folds.values())
        after = fmean(fold["monthly_daily_minimum_temperature"][selected][metric] for fold in folds.values())
        lines.append(f"| {label} | {before:.5f} | {after:.5f} | {after-before:+.5f} |")
    lines.extend(["", "## 원해상도 SSP2-4.5", "",
                  f"192×288 격자에서 2015–2100년 일별 실현값 {data['members']}개를 사용했다. "
                  f"{data['rows']:,}행의 ID와 기후 지표 15개의 형식·유한성을 확인했다. "
                  f"연도 처리 묶음을 바꿔 계산한 {data['independently_replayed_rows']:,}행이 파일과 일치했다.",
                  "", f"- [원해상도 Parquet]({FILENAME})",
                  "- [보류 검증 원본](V13-paired-validation.json)",
                  "- [파일 검증 원본](V13-file-verification.json)", ""])
    pending = path.with_suffix(".tmp")
    pending.write_text("\n".join(lines), encoding="utf-8")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    validation = read(args.validation)
    production = read(args.native / "run.json")
    audit = read(args.audit / "run.json")
    config, replay, rows = check_runs(validation, production, audit, args.mode)
    row = replay["tile_rows"][0]
    suffix = f"tile-{row:03d}-{args.mode}.nc"
    check = read(args.audit / f"tile-{row:03d}-check.json")
    if not check["exact_v12_replay"] or check["index_years_used"] != replay["index_years_used"]:
        raise ValueError("The audit did not reproduce the old daily minimum-temperature branch")
    with xr.open_dataset(args.audit / suffix) as valid, xr.open_dataset(args.native / suffix) as chosen:
        xr.testing.assert_equal(valid, chosen)
        independently_replayed = xr.merge([baseline(TEST_SCENARIO, [row]).drop_vars(list(COLUMNS)), valid],
                                           join="exact")[list(CLIMX_INDEX_COLUMNS)].load()
    old_receipt = read(PREVIOUS / "V12-file-verification.json")
    original = PREVIOUS / old_receipt["filename"]
    if digest(original) != old_receipt["sha256"]:
        raise ValueError("The V12 file no longer matches its verification record")
    replayed = tile_files(args.native, args.mode, rows)
    unchanged = baseline(TEST_SCENARIO, rows).drop_vars(list(COLUMNS))
    estimate = xr.merge([unchanged, replayed], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    if dict(estimate.sizes) != {"time": 86, "lat": len(LAT), "lon": len(LON)}:
        raise ValueError("Expected one forecast for each native grid cell and year")
    np.testing.assert_array_equal(estimate.time.dt.year.values, np.arange(2015, 2101))
    np.testing.assert_allclose(estimate.lat.values, LAT, rtol=0., atol=1.e-5)
    np.testing.assert_allclose(estimate.lon.values, LON, rtol=0., atol=1.e-5)
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / FILENAME
    pending = output.with_suffix(".part.parquet")
    write_kaggle_submission_parquet(estimate, pending, compression="zstd")
    details = verify_parquet(pending)
    difference = match_previous(pending, original)
    audited = verify_audit_rows(pending, independently_replayed, row)
    details.update(filename=FILENAME, target=TEST_SCENARIO, candidate=args.mode, members=config["members"],
                   tiles=len(rows), independently_replayed_rows=audited, changed_rows_from_v12=difference,
                   v12_sha256=old_receipt["sha256"], validation_sha256=digest(args.validation),
                   forecast_elapsed_seconds=production["elapsed_seconds"], sources=config["model_sources"])
    pending.replace(output)
    record(args.out / "V13-file-verification.json", details)
    shutil.copy2(args.validation, args.out / "V13-paired-validation.json")
    write_report(args.out / "ClimX-V13-검증.md", details, validation, args.mode)
    print(f"{output} {details['rows']:,} rows {audited:,} independently replayed SHA-256 {details['sha256']}", flush=True)


if __name__ == "__main__":
    main()
