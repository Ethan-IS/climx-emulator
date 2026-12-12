"""Choose a matched V16 backtest and verify its original-resolution forecast."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from statistics import fmean

import numpy as np
import xarray as xr

from run_v16 import (
    BRANCHES, CLIMX_INDEX_COLUMNS, CURRENT, LOWER, MODES, PERIODS, SECTIONS, TEST_SCENARIO, TRAIN_SCENARIOS,
    UPPER, V15, calibrated_name, digest, original_forecast, read, record, tile_files,
)
from run_threshold_weather import native_regions, region_fingerprint
from package_threshold_weather import SCENARIOS, verify_changes
from package_v8 import verify_audit_rows
from run_v7 import LAT, LON, verify_parquet, write_kaggle_submission_parquet
from seasonal_transition import TAIL_TRANSITION

FILENAME = "submission_climx_native_v16.parquet"
PREVIOUS = V15.parents[2] / "outputs" / "ClimX-V15"
MAIN_PERIODS = ("2015-2100", "2015-2099")
EARLY = "2015-2057"
TOL = 1.e-8


def compare(validation):
    if set(validation["folds"]) != set(TRAIN_SCENARIOS):
        raise ValueError("V16 requires the three matched V15 holdouts")
    folds = validation["folds"]
    configs = validation["configuration"]
    for case, held_out in folds.items():
        if held_out["land_cells"] != 1746 or held_out["regions"] != 46 or held_out["maximum_score_disagreement"] > TOL:
            raise ValueError(f"{case} differs from the paired evaluation")
        for section in SECTIONS:
            source = configs[case][section]
            if case in source["train"] or source["members"] != 48:
                raise ValueError(f"{case} validation training split has changed")
    weak_fold = folds["ssp126"]["scores"]
    summary = {}
    for mode in MODES:
        shifts = {period: fmean(folds[case]["scores"][period][mode]["nNSE"]
                                - folds[case]["scores"][period][CURRENT]["nNSE"] for case in TRAIN_SCENARIOS)
                  for period in MAIN_PERIODS}
        stable = all(abs(folds[case]["scores"][period][mode][code] - folds[case]["scores"][period][CURRENT][code]) <= TOL
                     for case in TRAIN_SCENARIOS if not configs[case][LOWER]["weak_warming_weight"]
                     for period in MAIN_PERIODS for code in CLIMX_INDEX_COLUMNS)
        thresholds = all(weak_fold[period][mode][code] >= weak_fold[period][CURRENT][code] - TOL
                         for period in MAIN_PERIODS for code in ("SU", "ID"))
        early = weak_fold[EARLY][mode]["nNSE"] - weak_fold[EARLY][CURRENT]["nNSE"]
        eligible = stable and thresholds and min(shifts.values()) > TOL and early > TOL
        summary[mode] = {"mean_nNSE_gain": shifts, "early_ssp126_nNSE_gain": early,
                         "stronger_folds_preserved": stable, "summer_and_ice_days_preserved": thresholds,
                         "eligible": eligible}
    candidates = [name for name, values in summary.items() if values["eligible"]]
    selected = max(candidates, key=lambda mode: min(summary[mode]["mean_nNSE_gain"].values())) if candidates else None
    return {"selected": selected, "comparison": summary}


def collect(section, mode, native, audit, validation):
    full = read(native / "run.json")
    config = full["configuration"][TEST_SCENARIO][section]
    independent = read(audit / "run.json")["configuration"][TEST_SCENARIO][section]
    rows = list(range(0, len(LAT), config["tile_size"]))
    if (config["train"] != list(TRAIN_SCENARIOS) or config["members"] != 64 or config["tile_rows"] != rows
            or config["used_latitude_indices"] != list(range(len(LAT))) or config["longitude_indices"] != list(range(len(LON)))
            or config["v15_section"] != section or config["spatial_support"] != region_fingerprint()
            or list(config["temperature_transition"]) != [mode]):
        raise ValueError(f"Unexpected SSP2-4.5 forecast layout for {section}")
    comparable = ("train", "members", "batch", "v15_sources", "sources_v16", "model_sources", "stationary_bias",
                  "spatial_support", "weak_warming_weight", "control_v15_sha256", "holdout_score_sha256")
    if (any(independent[name] != config[name] for name in comparable)
            or independent["temperature_transition"][mode] != config["temperature_transition"][mode]
            or len(independent["tile_rows"]) != 1 or independent["tile_rows"] != independent["exact_replay_rows"]
            or independent["index_years_used"] == config["index_years_used"] or not independent["full_horizon"]):
        raise ValueError(f"{section} independent daily replay configuration has changed")
    if section == UPPER and independent["fast_daylight"] == config["fast_daylight"]:
        raise ValueError("The independent daytime replay must use the reference daily calculation")
    for case in TRAIN_SCENARIOS:
        tested = validation["configuration"][case][section]
        if any(tested[key] != config[key] for key in ("sources_v16", "v15_sources", "model_sources", "holdout_score_sha256")):
            raise ValueError(f"{section} production and {case} holdout used different code")
    replay_row = independent["tile_rows"][0]
    proof = read(audit / section / f"tile-{replay_row:03d}-{section}-check.json")
    if not proof["exact_v15_replay"] or proof["recomputed_years"] != 85:
        raise ValueError(f"{section} did not reproduce the V15 forecast independently")
    checks = [read(native / section / f"tile-{row:03d}-{section}-check.json") for row in rows]
    if (sum(x["active_cells"] for x in checks) != config["spatial_support"]["active_cells"]
            or any(item["modes"] != [mode] or item["section"] != section for item in checks)):
        raise ValueError(f"{section} did not use the pinned correction mask or method")
    filename = f"tile-{replay_row:03d}-{calibrated_name(section, mode)}.nc"
    with xr.open_dataset(audit / section / filename) as expected, xr.open_dataset(native / section / filename) as built:
        xr.testing.assert_equal(expected, built)
        audited = expected.load()
    result = tile_files(native / section, calibrated_name(section, mode), rows)
    return result, audited, replay_row, rows, config


def write_report(output, validation, proof):
    mode = proof["selected"]
    folds = validation["folds"]
    text = [
        "# ClimX 원해상도 V16", "",
        "예측된 전 지구 평균 기온이 역사적 자연변동 폭에서 벗어나는 정도에 따라 "
        "V15의 계절 평균 기온 편향 보정을 서서히 적용했다. "
        "시나리오를 하나씩 통째로 보류한 뒤 V15와 같은 48개 실현값과 "
        "AR6 46개 권역의 육지 격자 1,746곳에서 평가했다. 연간 지표는 "
        "보정한 일별 예측에 공식 코드를 적용해 계산했다. [ClimX 공식 규정](https://ipl-uv.github.io/ClimX/#faq)", "",
    ]
    if mode == TAIL_TRANSITION:
        text.extend(["초기에는 지역과 날짜별 역사적 기온 10·90백분위수 인근의 일별 보정도 줄였다.", ""])
    text.extend(["## 세 보류 시나리오 전체 nNSE", "",
                 "| 기간 | 보류 조건 | V15 | V16 | 변화 |", "|---|---|---:|---:|---:|"])
    for first, end in PERIODS:
        period = f"{first}-{end}"
        pairs = [tuple(folds[case]["scores"][period][key]["nNSE"] for key in (CURRENT, mode))
                 for case in TRAIN_SCENARIOS]
        for case, (before, after) in zip((*TRAIN_SCENARIOS, "평균"), (*pairs, tuple(map(fmean, zip(*pairs, strict=True)))), strict=True):
            text.append(f"| {first}–{end} | {SCENARIOS.get(case, case)} | {before:.8f} | {after:.8f} | {after-before:+.8f} |")
    text.extend(["", "## SSP1-2.6의 기온 지표", "",
                 "| 지표 | 2015–2057 변화 | 2015–2100 변화 | 2015–2099 변화 |",
                 "|---|---:|---:|---:|"])
    for index, label in (("CSDI", "한파 지속일"), ("TXx", "가장 더운 날 기온"), ("FD", "서리일"),
                         ("GSL", "생육기간"), ("SU", "여름일"), ("ID", "결빙일")):
        data = folds["ssp126"]["scores"]
        changes = [data[period][mode][index] - data[period][CURRENT][index] for period in (EARLY, *MAIN_PERIODS)]
        text.append(f"| {label} | " + " | ".join(f"{change:+.8f}" for change in changes) + " |")
    text.extend([
        "", "## SSP2-4.5 원해상도 파일", "",
        f"192×288 격자에서 {proof['rows']:,}행과 기후 지표 15개를 확인했다. "
        f"새 기온 보정은 AR6 평가 격자 {proof['regional_application']['active_cells']:,}곳에 적용했다. "
        "평가 권역 밖에는 V15 예측을 사용했다. "
        f"별도 일별 계산에서 재현한 {proof['independently_replayed_rows']:,}행이 최종 파일과 일치했다.", "",
        f"- [원해상도 Parquet]({FILENAME})",
        "- [보류 검증 기록](V16-paired-validation.json)",
        "- [후보 비교 기록](V16-selection.json)",
        "- [파일 검증 기록](V16-file-verification.json)", "",
    ])
    report = output / "ClimX-V16-검증.md"
    pending = report.with_suffix(".pending.md")
    pending.write_text("\n".join(text), encoding="utf-8")
    pending.replace(report)


def assemble(args, validation, selection):
    mode = selection["selected"]
    if mode is None:
        raise ValueError("No daily calibration passed the paired and early-period comparisons")
    original_proof = read(PREVIOUS / "V15-file-verification.json")
    original_parquet = PREVIOUS / original_proof["filename"]
    if digest(original_parquet) != original_proof["sha256"]:
        raise ValueError("The V15 control Parquet differs from its verification record")
    branches = {section: collect(section, mode, args.native, args.audit, validation) for section in SECTIONS}
    _, _, row, rows, _ = branches[LOWER]
    if any(branch[2] != row or branch[3] != rows for branch in branches.values()):
        raise ValueError("The day and night projections use incompatible tile layouts")
    changed = [col for section in SECTIONS for col in BRANCHES[section]]
    base = original_forecast(TEST_SCENARIO, rows).drop_vars(changed)
    new = xr.merge([base, *(branch[0] for branch in branches.values())], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    retained = base.isel(lat=slice(row, row + len(branches[LOWER][1].lat)))
    expected = xr.merge([retained, *(branch[1] for branch in branches.values())], join="exact")[list(CLIMX_INDEX_COLUMNS)]
    if dict(new.sizes) != {"time": 86, "lat": len(LAT), "lon": len(LON)}:
        raise ValueError("Invalid output geometry")
    np.testing.assert_allclose(new.lat, LAT, atol=1.e-5, rtol=0.)
    np.testing.assert_allclose(new.lon, LON, atol=1.e-5, rtol=0.)
    np.testing.assert_array_equal(new.time.dt.year.values, np.arange(2015, 2101))
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / FILENAME
    temporary = file.with_suffix(".partial.parquet")
    write_kaggle_submission_parquet(new, temporary, compression="zstd")
    proof = verify_parquet(temporary)
    counts = verify_changes(temporary, original_parquet, changed, (("tasmin", mode), ("tasmax", mode)), native_regions().ravel())
    config = branches[LOWER][4]
    proof.update(
        filename=FILENAME, selected=mode, target=TEST_SCENARIO, members=config["members"],
        independently_replayed_rows=verify_audit_rows(temporary, expected, row),
        changed_rows_from_v15=counts, v15_sha256=original_proof["sha256"],
        validation_sha256=digest(args.validation / "run.json"), sources=config["sources_v16"],
        regional_application=region_fingerprint(), weak_warming_weight=config["weak_warming_weight"],
        last_adjusted_year=config["last_changed_year"][mode],
        elapsed_seconds=read(args.native / "run.json")["elapsed_seconds"],
    )
    temporary.replace(file)
    record(args.out / "V16-file-verification.json", proof)
    record(args.out / "V16-selection.json", selection)
    shutil.copy2(args.validation / "run.json", args.out / "V16-paired-validation.json")
    write_report(args.out, validation, proof)
    print(f"{file} {proof['rows']:,} rows {proof['independently_replayed_rows']:,} replayed SHA-256 {proof['sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="purpose", required=True)
    choose = subcommands.add_parser("choose")
    pack = subcommands.add_parser("assemble")
    for command in (choose, pack):
        command.add_argument("--validation", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    pack.add_argument("--native", type=Path, required=True)
    pack.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    validation = read(args.validation / "run.json")
    selection = compare(validation)
    if args.purpose == "choose":
        record(args.out, selection)
        print(selection)
    else:
        assemble(args, validation, selection)


if __name__ == "__main__":
    main()
