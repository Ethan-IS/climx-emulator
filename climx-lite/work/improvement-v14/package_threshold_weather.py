"""Package a selected threshold emulator and verify it against the original native file."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from statistics import fmean

import numpy as np
import pyarrow.parquet as pq
import xarray as xr

from package_regimes import BASE, FILENAME, SCENARIOS
from package_v8 import verify_audit_rows
from run_threshold_weather import (
    CLIMX_INDEX_COLUMNS, COLUMNS, CONTROL, MODES, PERIODS, TEST_SCENARIO, TRAIN_SCENARIOS,
    digest, native_regions, read, record, reference, region_fingerprint, tile_files, variants,
)
from run_v7 import LAT, LON, verify_parquet, write_kaggle_submission_parquet
from threshold_archive import FIELDS
from threshold_weather import CONSENSUS

DISPLAY = {"TXx": "가장 더운 날", "TNn": "가장 추운 밤", "SU": "여름일", "TR": "열대야",
           "FD": "서리일", "ID": "결빙일", "WSDI": "폭염 지속일", "CSDI": "한파 지속일"}
CALIBRATION_FILES = ("threshold_archive.py", "threshold_weather.py")


def matching_calibration(first, second):
    return all(first["threshold_sources"][name] == second["threshold_sources"][name]
               for name in CALIBRATION_FILES)


def collect(field, mode, native, replay, validation):
    full_run = read(native / "run.json")
    trained = full_run["configuration"][TEST_SCENARIO]
    audit = read(replay / "run.json")["configuration"][TEST_SCENARIO]
    rows = list(range(0, len(LAT), trained["tile_size"]))
    if (trained["train"] != list(TRAIN_SCENARIOS) or trained["members"] != 64 or trained["tile_rows"] != rows
            or trained["used_latitude_indices"] != list(range(len(LAT))) or trained["longitude_indices"] != list(range(len(LON)))
            or mode not in trained["threshold_branches"][field] or TEST_SCENARIO in trained["threshold_archives"][field]):
        raise ValueError(f"{field} does not include the full production geometry and training split")
    comparable = ("input_v13_sha256", "model_sources", "batch", "members", "train", "target")
    if (any(audit[name] != trained[name] for name in comparable) or mode not in audit["threshold_branches"][field]
            or not matching_calibration(audit, trained)
            or audit["threshold_archives"][field] != trained["threshold_archives"][field]
            or audit["index_years_used"] == trained["index_years_used"] or len(audit["tile_rows"]) != 1
            or audit["tile_rows"] != audit["exact_replay_rows"]):
        raise ValueError(f"{field} independent replay uses incompatible configuration")
    for scenario, scores in validation["folds"].items():
        fold = validation["configuration"][scenario]
        if (fold["members"] != 48 or mode not in fold["threshold_branches"][field] or scenario in fold["train"]
                or not matching_calibration(fold, trained) or scores["land_cells"] != 1746
                or scores["regions"] != 46):
            raise ValueError(f"{field} uses an unmatched validation fold for {scenario}")
    row = audit["tile_rows"][0]
    prefix = f"tile-{row:03d}-{field}"
    item = read(replay / f"{prefix}-check.json")
    if not item["exact_v13_replay"] or item["index_years_used"] != audit["index_years_used"]:
        raise ValueError(f"{field} replay did not reproduce the V13 control")
    name = f"{prefix}-{mode}.nc"
    with xr.open_dataset(replay / name) as independent, xr.open_dataset(native / name) as forecast:
        audited = independent.load()
        if trained.get("regional_application"):
            if trained["regional_application"] != region_fingerprint():
                raise ValueError("The native forecast uses an unexpected region mask")
            before = reference(TEST_SCENARIO, [row])[list(COLUMNS[field])]
            active = native_regions()[row:row + len(before.lat)]
            condition = xr.DataArray(active, dims=("lat", "lon"), coords={"lat": before.lat, "lon": before.lon})
            audited = audited.where(condition, before)
        xr.testing.assert_equal(audited, forecast)
    result = tile_files(native, f"{field}-{mode}", rows)
    sources = {**trained["threshold_sources"], **trained.get("daylight_fast_replay", {})}
    return result, audited, row, rows, full_run["elapsed_seconds"], sources, trained.get("regional_application")


def verify_changes(output, prior, columns, selected, region):
    after, before = pq.ParquetFile(output), pq.ParquetFile(prior)
    if (before.schema_arrow.remove_metadata() != after.schema_arrow.remove_metadata()
            or after.metadata.num_rows != before.metadata.num_rows):
        raise ValueError("Unexpected official Kaggle schema or row count")
    changes = dict.fromkeys(CLIMX_INDEX_COLUMNS, 0)
    forecasts = after.iter_batches(batch_size=131_072)
    baseline = before.iter_batches(batch_size=131_072)
    for new, old in zip(forecasts, baseline, strict=True):
        ids = new.column(0).to_numpy()
        np.testing.assert_array_equal(ids, old.column(0).to_numpy())
        inactive = ~region[ids % len(region)] if region is not None else np.zeros(ids.shape, dtype=bool)
        for index, name in enumerate(CLIMX_INDEX_COLUMNS, 1):
            touched = new.column(index).to_numpy() != old.column(index).to_numpy()
            if (name not in columns and touched.any()) or (touched & ((ids < len(LAT) * len(LON)) | inactive)).any():
                raise ValueError(f"Unexpected change to the shared daily forecast of {name}")
            changes[name] += int(touched.sum())
    counts = {"tasmin": ("FD", "TR"), "tasmax": ("ID", "SU")}
    if any(sum(changes[code] for code in counts[field]) == 0 for field, _ in selected):
        raise ValueError("The selected daily model did not change a targeted temperature threshold")
    return changes


def report(path, validation, label, chosen, receipt):
    subjects = {"tasmin": "일 최저기온의 0°C·20°C 부근", "tasmax": "일 최고기온의 0°C·25°C 부근"}
    treatment = "과 ".join(subjects[field] for field, _ in chosen)
    all_columns = [code for code in CLIMX_INDEX_COLUMNS if any(code in COLUMNS[field] for field, _ in chosen)]
    lines = ["# ClimX V14 검증", "",
             f"{treatment}의 기온 분포를 보정했다. 월별로 모은 학습 날씨에서 각 기간의 평균 기온을 빼고 "
             "일별 변동 분포를 비교했다. 그 분포를 예측된 온난화 수준으로 옮겨 연도·지역별로 임계값을 "
             "넘는 날의 비율을 추정했다. 연간 지표는 보정한 일별 예측에서 계산했다. "
             "[ClimX 공식 규정](https://ipl-uv.github.io/ClimX/#faq)", ""]
    consensus_fields = {"tasmin": "최저기온", "tasmax": "최고기온"}
    cautious = [consensus_fields[field] for field, mode in chosen if mode == CONSENSUS]
    if cautious:
        names = "·".join(cautious)
        lines.extend([f"{names}은 관측 분포를 옮겨 구한 빈도와 온난화 수준으로 직접 추정한 빈도가 같은 방향을 "
                      "가리키는 쪽으로 보정했다.", ""])
    lines.extend(["## V13과 같은 보류 검증", "",
                  "시나리오를 하나씩 전부 보류했다. 각 시나리오에서 48개 일별 실현값을 사용해 "
                  "AR6 46개 권역의 원해상도 육지 격자 1,746곳에서 점수를 계산했다.", ""])
    for first, last in PERIODS:
        period = f"{first}-{last}"
        columns = [DISPLAY[name] for name in all_columns] + ["전체 V13", "전체 V14", "전체 변화"]
        lines.extend([f"### {first}–{last}", "",
                      "| 보류 조건 | " + " | ".join(columns) + " |",
                      "|---|" + "---:|" * len(columns)])
        entries = []
        for case in TRAIN_SCENARIOS:
            numeric = validation["folds"][case]["scores"][period]
            old, new = numeric[CONTROL], numeric[label]
            values = [*(new[name] - old[name] for name in all_columns), old["nNSE"], new["nNSE"],
                      new["nNSE"] - old["nNSE"]]
            entries.append(values)
        headings = [*(SCENARIOS[key] for key in TRAIN_SCENARIOS), "평균"]
        for title, values in zip(headings, [*entries, list(map(fmean, zip(*entries, strict=True)))], strict=True):
            fields = (f"{v:.6f}" if i in (len(all_columns), len(all_columns) + 1) else f"{v:+.6f}"
                      for i, v in enumerate(values))
            lines.append(f"| {title} | " + " | ".join(fields) + " |")
        lines.append("")
    lines.extend(["## SSP2-4.5 원해상도 파일", "",
                  f"192×288 격자에서 2015–2100년 일별 실현값 64개를 사용했다. {receipt['rows']:,}행과 "
                  "15개 기후 지표의 형식·값 범위를 확인했다. 독립적으로 계산한 "
                  f"{receipt['independently_replayed_rows']:,}행이 파일과 일치했다.", ""])
    if receipt["regional_application"]:
        count = receipt["regional_application"]["active_cells"]
        lines.extend([f"AR6 평가 격자 {count:,}곳에는 새 기온 보정을 적용했다. 평가 권역 밖에는 V13 일별 예측에서 계산한 지표를 사용했다.", ""])
    lines.extend([
                  f"- [원해상도 Parquet]({FILENAME})",
                  "- [보류 검증 원본](V14-paired-validation.json)",
                  "- [파일 검증 원본](V14-file-verification.json)"])
    if receipt.get("reference_scoring_replay_sha256"):
        lines.append("- [공식 평가 코드로 다시 계산한 점수](V14-official-scorer-replay.json)")
    lines.append("")
    staging = path.with_suffix(".tmp")
    staging.write_text("\n".join(lines), encoding="utf-8")
    staging.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--official-scores", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    for field in FIELDS:
        parser.add_argument(f"--{field}", nargs=3, metavar=("MODE", "NATIVE", "AUDIT"))
    args = parser.parse_args()
    selected = [(field, values[0]) for field in FIELDS if (values := getattr(args, field))]
    if not selected or any(mode not in MODES for _, mode in selected):
        parser.error("Specify a mode and its verified native and audit directories")
    label = next(name for name, group in variants(selected) if group == tuple(selected))
    validation = read(args.validation)
    if set(validation["folds"]) != set(TRAIN_SCENARIOS):
        raise ValueError("All three paired holdouts are required")
    if args.official_scores:
        verified_scores = read(args.official_scores)
        if (verified_scores["selected"] != label or verified_scores["max_absolute_score_difference"] > 1.e-8
                or set(verified_scores["folds"]) != set(TRAIN_SCENARIOS)):
            raise ValueError("The reference scoring replay is for a different selected forecast")
    previous = read(BASE / "V13-file-verification.json")
    prior = BASE / previous["filename"]
    if digest(prior) != previous["sha256"]:
        raise ValueError("The V13 input differs from the verified artifact")
    produced = {}
    for field, mode in selected:
        params = getattr(args, field)
        produced[field] = collect(field, mode, Path(params[1]), Path(params[2]), validation)
    row, rows = list(produced.values())[0][2:4]
    if any(result[2:4] != (row, rows) for result in produced.values()):
        raise ValueError("Both daily forecasts must use the same native geometry and audit row")
    region = list(produced.values())[0][6]
    if any(result[6] != region for result in produced.values()):
        raise ValueError("Both daily forecasts must use the same regional geometry")
    active = native_regions().ravel() if region else None
    columns = sorted({name for field, _ in selected for name in COLUMNS[field]})
    baseline = reference(TEST_SCENARIO, rows).drop_vars(columns)
    estimate = xr.merge([baseline, *(result[0] for result in produced.values())],
                        join="exact")[list(CLIMX_INDEX_COLUMNS)]
    independently_run = xr.merge([reference(TEST_SCENARIO, [row]).drop_vars(columns),
                                  *(result[1] for result in produced.values())],
                                 join="exact")[list(CLIMX_INDEX_COLUMNS)]
    if dict(estimate.sizes) != {"time": 86, "lat": len(LAT), "lon": len(LON)}:
        raise ValueError("Unexpected native grid dimensions")
    np.testing.assert_array_equal(estimate.time.dt.year.values, np.arange(2015, 2101))
    np.testing.assert_allclose(estimate.lat.values, LAT, atol=1.e-5, rtol=0.)
    np.testing.assert_allclose(estimate.lon.values, LON, atol=1.e-5, rtol=0.)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / FILENAME
    pending = path.with_suffix(".part.parquet")
    write_kaggle_submission_parquet(estimate, pending, compression="zstd")
    results = verify_parquet(pending)
    results.update(filename=FILENAME, target=TEST_SCENARIO, candidate=label, members=64,
                   changed_rows_from_v13=verify_changes(pending, prior, columns, selected, active),
                   independently_replayed_rows=verify_audit_rows(pending, independently_run, row),
                   v13_sha256=previous["sha256"], validation_sha256=digest(args.validation), tiles=len(rows),
                   regional_application=region,
                   forecast_elapsed_seconds={field: result[4] for field, result in produced.items()},
                   sources={field: result[5] for field, result in produced.items()})
    if args.official_scores:
        results["reference_scoring_replay_sha256"] = digest(args.official_scores)
    pending.replace(path)
    record(args.out / "V14-file-verification.json", results)
    shutil.copy2(args.validation, args.out / "V14-paired-validation.json")
    if args.official_scores:
        shutil.copy2(args.official_scores, args.out / "V14-official-scorer-replay.json")
    report(args.out / "ClimX-V14-검증.md", validation, label, selected, results)
    print(f"{path} {results['rows']:,} rows {results['independently_replayed_rows']:,} replayed SHA-256 {results['sha256']}")


if __name__ == "__main__":
    main()
