"""Independently rescore V15 and package its original-resolution submission."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil
from statistics import fmean

import numpy as np
import xarray as xr

from run_v15 import (
    BRANCHES, CLIMX_INDEX_COLUMNS, CURRENT, LOWER, MODES, PERIODS, STATIONARY, TEST_SCENARIO, TRAIN_SCENARIOS,
    UPPER, baseline_paths, digest, latest, native_regions, read, record, region_fingerprint, tile_files,
    validation_predictions,
)
from package_threshold_weather import SCENARIOS, verify_changes
from package_v8 import verify_audit_rows
from climx_native import sampled_score as reference_score
from run_v7 import LAT, LON, verify_parquet, write_kaggle_submission_parquet

FILENAME = "submission_climx_native_v15.parquet"
BASE = Path(__file__).resolve().parents[3] / "outputs" / "ClimX-V14"


@dataclass(frozen=True)
class Projection:
    full: xr.Dataset
    replay: xr.Dataset
    row: int
    tile_starts: list[int]
    configuration: dict
    wall_seconds: float


def rescore(folder, chosen, destination):
    validation = read(folder / "run.json")
    if set(validation["folds"]) != set(TRAIN_SCENARIOS):
        raise ValueError("The score replay requires all three paired folds")
    pending = {}
    largest = 0.
    for case in TRAIN_SCENARIOS:
        cfg = validation["configuration"][case]
        results = validation["folds"][case]
        if results["land_cells"] != 1746 or results["regions"] != 46 or cfg["members"] != 48 or case in cfg["train"]:
            raise ValueError(f"The holdout footprint for {case} differs from V14")
        latitude = np.asarray(cfg["used_latitude_indices"])
        longitude = np.asarray(cfg["longitude_indices"])
        outcomes = validation_predictions(case, cfg, folder / case, (chosen,))
        observed = tile_files(baseline_paths(case)[-1], "truth", cfg["tile_rows"])
        compare = {}
        for first, end in PERIODS:
            tag = f"{first}-{end}"
            dates = slice(f"{first}-01-01", f"{end}-01-01")
            expected = results["scores"][tag]
            metrics = {}
            for model, forecast in outcomes.items():
                values = reference_score(observed.sel(time=dates), forecast.sel(time=dates), latitude, longitude)
                difference = max(abs(values[code] - expected[model][code]) for code in values)
                largest = max(largest, difference)
                metrics[model] = values
            compare[tag] = metrics
            print(case, tag, {model: round(value["nNSE"], 9) for model, value in metrics.items()}, flush=True)
        pending[case] = compare
    if largest > 1.e-8:
        raise ValueError(f"The reference scorer differs from the paired evaluation by {largest}")
    record(destination, {"selected": chosen, "folds": pending, "maximum_score_disagreement": largest,
                         "validation_sha256": digest(folder / "run.json")})


def collect(section, mode, native, audit, validation):
    complete = read(native / "run.json")
    record_data = complete["configuration"][TEST_SCENARIO]
    independent = read(audit / "run.json")["configuration"][TEST_SCENARIO]
    rows = list(range(0, len(LAT), record_data["tile_size"]))
    if (record_data["train"] != list(TRAIN_SCENARIOS) or record_data["members"] != 64
            or record_data["tile_rows"] != rows or record_data["used_latitude_indices"] != list(range(len(LAT)))
            or record_data["longitude_indices"] != list(range(len(LON))) or record_data["v15_section"] != section
            or record_data["v15_methods"] != [mode] or record_data["spatial_support"] != region_fingerprint()):
        raise ValueError(f"{section} did not run on the full pinned native grid")
    equivalent = ("model_sources", "v15_sources", "v15_section", "v15_methods", "stationary_bias", "train", "members",
                  "batch", "spatial_support", "weak_warming_weight")
    if (any(independent[key] != record_data[key] for key in equivalent)
            or independent["index_years_used"] == record_data["index_years_used"]
            or len(independent["tile_rows"]) != 1 or independent["tile_rows"] != independent["exact_replay_rows"]):
        raise ValueError(f"The independent {section} forecast does not use a verified reproduction configuration")
    for case in TRAIN_SCENARIOS:
        pinned = validation["configuration"][case]
        if case in pinned["train"] or pinned["v15_sources"] != record_data["v15_sources"]:
            raise ValueError(f"The {section} production model differs from {case} holdout validation")
    row = independent["tile_rows"][0]
    checked = read(audit / f"tile-{row:03d}-{section}-check.json")
    if not checked["exact_v14_replay"]:
        raise ValueError("The control could not be independently reproduced from daily predictions")
    checks = [read(native / f"tile-{tile:03d}-{section}-check.json") for tile in rows]
    if sum(x["selected_grid_cells"] for x in checks) != record_data["spatial_support"]["active_cells"]:
        raise ValueError(f"{section} has the wrong number of calibrated grid points")
    name = f"tile-{row:03d}-{section}-{mode}.nc"
    with xr.open_dataset(audit / name) as expected, xr.open_dataset(native / name) as built:
        xr.testing.assert_equal(expected, built)
        audited = expected.load()
    return Projection(tile_files(native, f"{section}-{mode}", rows), audited, row, rows, record_data,
                      complete["elapsed_seconds"])


def report(output, score_file, mode, proof):
    panel = score_file["folds"]
    descriptions = {
        "protected-thresholds": "온난화가 약할수록 0°C와 25°C 부근의 일 최고기온을 V14 예측에 가깝게 유지했다.",
        "recalibrated-thresholds": "온난화가 약해질수록 0°C와 25°C 통과 빈도를 세 추정법이 공통으로 지지하는 방향으로 보정했다.",
        "damped-daytime": "온난화가 약해질수록 일 최고기온의 계절 평균 보정 폭을 줄이고, 0°C와 25°C 통과 빈도는 학습 자료에서 따로 추정했다.",
    }
    lines = ["# ClimX 원해상도 V15", "",
             "계절별 평균 기온 편향을 일별 예측에 반영했다. " + descriptions[mode] +
             " 보정 강도는 예측된 전 지구 온난화의 변화 폭과 과거 기온의 자연변동으로 정했다. "
             "연간 지표는 보정된 일별 예측에서 공식 코드로 다시 계산했다. "
             "[ClimX 공식 규정](https://ipl-uv.github.io/ClimX/#faq)", "",
             "## SSP1-2.6 여름일·결빙일", "",
             "| 기간 | 여름일 V14 | 여름일 평균 편향 후보 | 여름일 V15 | 결빙일 V14 | 결빙일 평균 편향 후보 | 결빙일 V15 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for first, stop in PERIODS:
        scores = panel["ssp126"][f"{first}-{stop}"]
        values = [scores[name][index] for index in ("SU", "ID") for name in (CURRENT, STATIONARY, mode)]
        lines.append(f"| {first}–{stop} | " + " | ".join(f"{x:.6f}" for x in values) + " |")
    lines.extend(["", "## 세 보류 시나리오 전체 nNSE", "",
                  "시나리오를 하나씩 통째로 보류했다. 이전과 같이 48개 일별 실현값과 AR6 46개 권역의 "
                  "원해상도 육지 격자 1,746곳을 사용했다.", "",
                  "| 기간 | 보류 조건 | V14 | 평균 편향 후보 | V15 | V14 대비 변화 |",
                  "|---|---|---:|---:|---:|---:|"])
    for first, stop in PERIODS:
        key = f"{first}-{stop}"
        rows = [[panel[case][key][name]["nNSE"] for name in (CURRENT, STATIONARY, mode)] for case in TRAIN_SCENARIOS]
        for case, values in zip((*TRAIN_SCENARIOS, "평균"), (*rows, list(map(fmean, zip(*rows, strict=True)))), strict=True):
            a, b, c = values
            lines.append(f"| {first}–{stop} | {SCENARIOS.get(case, case)} | {a:.6f} | {b:.6f} | {c:.6f} | {c-a:+.6f} |")
    lines.extend(["", "## SSP2-4.5 원해상도 파일", "",
                  f"64개 일별 실현값으로 192×288 격자의 {proof['rows']:,}행과 기후 지표 15개를 작성했다. "
                  f"AR6 평가 격자 {proof['regional_application']['active_cells']:,}곳에 새 보정을 적용했고, "
                  "평가 권역 밖에는 V14 예측을 사용했다. "
                  f"별도 실행 결과와 비교한 {proof['independently_replayed_rows']:,}행이 모두 일치했다.",
                  "", f"- [원해상도 Parquet]({FILENAME})",
                  "- [공식 평가 코드 재계산 기록](V15-official-scorer-replay.json)",
                  "- [원해상도 파일 검증 기록](V15-file-verification.json)", ""])
    target = output / "ClimX-V15-검증.md"
    pending = target.with_suffix(".tmp")
    pending.write_text("\n".join(lines), encoding="utf-8")
    pending.replace(target)


def package(args):
    original = read(BASE / "V14-file-verification.json")
    previous = BASE / original["filename"]
    if digest(previous) != original["sha256"]:
        raise ValueError("The V14 file being used as a control no longer matches its proof")
    result_file = args.validation / "run.json"
    validation = read(result_file)
    scoring = read(args.scores)
    if scoring["selected"] != args.mode or scoring["validation_sha256"] != digest(result_file):
        raise ValueError("The independent metric check is for a different forecast")
    lower = collect(LOWER, STATIONARY, args.native_lower, args.audit_lower, validation)
    upper = collect(UPPER, args.mode, args.native_upper, args.audit_upper, validation)
    if lower.tile_starts != upper.tile_starts or lower.row != upper.row:
        raise ValueError("V15's fields use different tile layouts")
    columns = list((*BRANCHES[LOWER], *BRANCHES[UPPER]))
    old = latest(TEST_SCENARIO, lower.tile_starts).drop_vars(columns)
    new = xr.merge([old, lower.full, upper.full], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    original_row = latest(TEST_SCENARIO, [lower.row]).drop_vars(columns)
    check = xr.merge([original_row, lower.replay, upper.replay], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    if dict(new.sizes) != {"time": 86, "lat": len(LAT), "lon": len(LON)}:
        raise ValueError("Invalid official output geometry")
    np.testing.assert_allclose(new.lat, LAT, atol=1.e-5, rtol=0.)
    np.testing.assert_allclose(new.lon, LON, atol=1.e-5, rtol=0.)
    np.testing.assert_array_equal(new.time.dt.year.values, np.arange(2015, 2101))
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / FILENAME
    partial = destination.with_suffix(".partial.parquet")
    write_kaggle_submission_parquet(new, partial, compression="zstd")
    proof = verify_parquet(partial)
    footprint = native_regions().ravel()
    counts = verify_changes(partial, previous, columns, (("tasmax", args.mode), ("tasmin", STATIONARY)), footprint)
    proof.update(filename=FILENAME, candidate=args.mode, target=TEST_SCENARIO, members=64,
                 independently_replayed_rows=verify_audit_rows(partial, check, lower.row),
                 changed_rows_from_v14=counts, v14_sha256=original["sha256"],
                 validation_sha256=digest(result_file), official_score_replay_sha256=digest(args.scores),
                 sources=upper.configuration["v15_sources"], regional_application=region_fingerprint(),
                 weak_warming_weight=upper.configuration["weak_warming_weight"],
                 elapsed_seconds={LOWER: lower.wall_seconds, UPPER: upper.wall_seconds})
    partial.replace(destination)
    record(args.out / "V15-file-verification.json", proof)
    shutil.copy2(args.scores, args.out / "V15-official-scorer-replay.json")
    shutil.copy2(result_file, args.out / "V15-paired-validation.json")
    report(args.out, scoring, args.mode, proof)
    print(f"{destination} {proof['rows']:,} rows {proof['independently_replayed_rows']:,} replayed SHA-256 {proof['sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    programs = parser.add_subparsers(dest="purpose", required=True)
    verify = programs.add_parser("rescore")
    assemble = programs.add_parser("assemble")
    for command in (verify, assemble):
        command.add_argument("--validation", type=Path, required=True)
        command.add_argument("--mode", choices=MODES, required=True)
        command.add_argument("--out", type=Path, required=True)
    for handle in ("scores", "native-lower", "audit-lower", "native-upper", "audit-upper"):
        assemble.add_argument(f"--{handle}", type=Path, required=True)
    args = parser.parse_args()
    if args.purpose == "rescore":
        rescore(args.validation, args.mode, args.out)
    else:
        package(args)


if __name__ == "__main__":
    main()
