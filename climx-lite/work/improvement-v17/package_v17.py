"""Select, assemble, and verify the original-resolution ClimX V17 artifact."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from statistics import fmean

import numpy as np
import xarray as xr

from run_v17 import (
    BASELINE,
    CLIMX_INDEX_COLUMNS,
    COLUMNS,
    TEST_SCENARIO,
    TRAIN_SCENARIOS,
    V16_OUTPUT,
    digest,
    read,
    record,
    tile_files,
    v16_forecast,
)
from run_threshold_weather import native_regions, region_fingerprint
from package_threshold_weather import SCENARIOS, verify_changes
from package_v8 import verify_audit_rows
from run_v7 import LAT, LON, verify_parquet, write_kaggle_submission_parquet

NAME = "submission_climx_native_v17.parquet"
MAIN_PERIODS = ("2015-2100", "2015-2099")
TARGETS = ("FD", "TR", "TNn")
TOL = 1.0e-8


def select(validation):
    if set(validation["folds"]) != set(TRAIN_SCENARIOS):
        raise ValueError("Candidate selection requires all three paired V16 validation folds")
    for case, panel in validation["folds"].items():
        split = validation["configuration"][case]
        if (
            panel["land_cells"] != 1746
            or panel["regions"] != 46
            or split["members"] != 48
            or case in split["train"]
        ):
            raise ValueError(f"Candidate {case} uses the wrong validation split or footprint")
    modes = validation["configuration"][TRAIN_SCENARIOS[0]]["v17_modes"]
    all_scores = {}
    for mode in modes:
        changes = {}
        for period in MAIN_PERIODS:
            changes[period] = {
                case: {
                    metric: points[mode][metric] - points[BASELINE][metric] for metric in ("nNSE", *COLUMNS)
                }
                for case in TRAIN_SCENARIOS
                for points in [validation["folds"][case]["scores"][period]]
            }
        averages = {
            period: {code: fmean(case[code] for case in folds.values()) for code in ("nNSE", *COLUMNS)}
            for period, folds in changes.items()
        }
        all_scores[mode] = {
            "per_fold_delta": changes,
            "mean_delta": averages,
            "target_metric_gains": {
                code: min(averages[period][code] for period in MAIN_PERIODS) for code in TARGETS
            },
            "min_overall_gain": min(averages[period]["nNSE"] for period in MAIN_PERIODS),
            "minimum_fold_gain": min(fold["nNSE"] for scores in changes.values() for fold in scores.values()),
        }
    improved = [mode for mode, info in all_scores.items() if info["min_overall_gain"] > TOL]

    def preference(mode):
        info = all_scores[mode]
        return (
            sum(score > TOL for score in info["target_metric_gains"].values()),
            info["min_overall_gain"],
            info["minimum_fold_gain"],
        )

    chosen = max(improved, key=preference) if improved else None
    return {"selected": chosen, "modes": all_scores}


def collect(native, audit, screening, reproduced, mode):
    complete = read(native / "run.json")
    trained = complete["configuration"][TEST_SCENARIO]
    independent = read(audit / "run.json")["configuration"][TEST_SCENARIO]
    rows = list(range(0, len(LAT), trained["tile_size"]))
    if (
        trained["train"] != list(TRAIN_SCENARIOS)
        or trained["members"] != 64
        or trained["tile_rows"] != rows
        or trained["used_latitude_indices"] != list(range(len(LAT)))
        or trained["longitude_indices"] != list(range(len(LON)))
        or trained["spatial_support"] != region_fingerprint()
        or mode not in trained["v17_modes"]
        or not trained["official_daily_indices"]
    ):
        raise ValueError("V17's SSP2-4.5 forecast differs from the full official geometry and training split")
    comparable = (
        "train",
        "members",
        "batch",
        "model_sources",
        "v15_sources",
        "sources_v16",
        "sources_v17",
        "spatial_support",
        "stationary_bias",
        "temperature_transition",
        "prior_v16_sha256",
        "validation_v16_sha256",
    )
    if (
        any(independent[k] != trained[k] for k in comparable)
        or any(
            independent["training_distribution_sources"].get(key) != value
            for key, value in trained["training_distribution_sources"].items()
        )
        or not independent["official_daily_indices"]
        or mode not in independent["v17_modes"]
        or trained["index_years_used"] == independent["index_years_used"]
        or len(independent["tile_rows"]) != 1
        or independent["tile_rows"] != independent["exact_replay_rows"]
    ):
        raise ValueError("V17 is missing its independent full-horizon official replay")
    for case in TRAIN_SCENARIOS:
        screened = screening["configuration"][case]
        validation = reproduced["configuration"][case]
        keys = ("model_sources", "sources_v17", "v15_sources", "sources_v16", "validation_v16_sha256")
        if (
            any(screened[key] != trained[key] or validation[key] != trained[key] for key in keys)
            or not validation["official_daily_indices"]
            or mode not in validation["v17_modes"]
            or screened["tile_rows"] != validation["tile_rows"]
            or screened["used_latitude_indices"] != validation["used_latitude_indices"]
            or screened["longitude_indices"] != validation["longitude_indices"]
            or screened["members"] != validation["members"]
            or screened["train"] != validation["train"]
            or any(
                screened["training_distribution_sources"].get(key) != value
                for key, value in validation["training_distribution_sources"].items()
            )
        ):
            raise ValueError(f"The matched {case} comparison did not use the same minimum-temperature model")
        for period, prior in screening["folds"][case]["scores"].items():
            paired = reproduced["folds"][case]["scores"][period]
            for model in (BASELINE, mode):
                expected = prior[model]
                np.testing.assert_allclose(
                    [paired[model][key] for key in expected], list(expected.values()), rtol=0.0, atol=TOL
                )

    row = independent["tile_rows"][0]
    proof = read(audit / f"tile-{row:03d}-check.json")
    if not proof["exact_v16_replay"]:
        raise ValueError("The independent V17 calculation could not reproduce the V16 control")
    checks = [read(native / f"tile-{tile:03d}-check.json") for tile in rows]
    if sum(item["active_cells"] for item in checks) != trained["spatial_support"]["active_cells"] or any(
        item["modes"] != trained["v17_modes"] or not item["official_indices"] for item in checks
    ):
        raise ValueError("Invalid native V17 tile coverage")
    filename = f"tile-{row:03d}-{mode}.nc"
    with xr.open_dataset(audit / filename) as expected, xr.open_dataset(native / filename) as forecast:
        xr.testing.assert_equal(forecast, expected)
        audited = expected.load()
    return tile_files(native, mode, rows), audited, row, rows, trained, complete["elapsed_seconds"]


def report(out, validation, proof):
    mode = proof["selected"]
    folds = validation["folds"]
    conditions = {
        "seasonal-quantiles": "월별 일 최저기온 분위수를 맞추고, 가장 추운 날의 기온을 추가로 보정했다.",
        "quantiles-thresholds-cold-tail": "월별 분위수와 서리·열대야 임계값 통과 빈도, 가장 낮은 최저기온을 함께 맞췄다.",
        "long-term-distribution": "장기 온난화 반응에 더 큰 비중을 두고, 월별 임계값 통과 빈도와 가장 낮은 최저기온을 함께 보정했다.",
        "aerosol-conditioned-distribution": "지역·계절별 에어로졸에 따른 최저기온 분포의 변화도 학습했다.",
        "conservative-distribution": "월별 분위수, 임계값 빈도, 가장 낮은 최저기온의 보정 폭을 작게 유지했다.",
        "warming-path-distribution": "최근 수십 년의 온난화 경로를 분포 예측에 반영했다.",
        "seasonal-spread-and-tail": "V16의 계절별 평균을 기준으로 최저기온의 변동 폭과 낮은 분위수의 변화를 다시 학습했다.",
        "support-weighted-distribution": "온난화 경로가 학습 범위와 잘 맞는 조건에서 분포 변화를 더 크게 반영했다.",
        "agreement-weighted-distribution": "독립적인 추정들이 같은 방향을 지지하는 분포 변화를 더 크게 반영했다.",
        "independent-thresholds-and-tail": "서리일·열대야 임계값 부근과 가장 낮은 기온의 분포 변화를 따로 반영했다.",
        "cold-spell-distribution": "월별 최저기온과 서리·열대야 임계값 통과를 유지하면서 한파 지속일에 영향을 주는 분포를 다시 보정했다.",
        "distribution-trend-and-cold-spells": "계절별 최저기온 분포의 시간 변화와 한파가 이어지는 기온 구간을 함께 보정했다.",
        "freezing-season-distribution": "최저기온 분포의 시간 변화는 유지하고, 0°C 부근에서는 계절별 변동 폭을 따로 반영했다. 온난화가 약한 경로에서는 서리일 빈도를 더 보수적으로 보정했다.",
        "retained-climatology-distribution": "V16의 장기 평균 보정을 바탕으로 계절별 최저기온 분포의 시간 변화를 새로 반영했다.",
        "lagged-distribution-response": "최근 수십 년 동안의 온난화와 계절에 따라 달라지는 최저기온 분포의 시간 변화를 반영했다.",
        "independent-distribution-response": "시나리오와 계절별로 근거가 일치하는 최저기온 분포의 시간 변화만 보정했다.",
    }
    text = [
        "# ClimX 원해상도 V17",
        "",
        "공식 학습 자료로 격자와 계절별 일 최저기온의 장기 분포를 다시 학습했다. "
        + conditions.get(mode, "학습한 분포 변화는 일별 최저기온에 적용했다.")
        + " V16과 같은 48개 실현값과 AR6 46개 권역의 육지 격자 1,746곳에서 시나리오를 하나씩 보류했다. "
        "연간 지표는 보정한 일별 기온에서 공식 코드로 다시 계산했다. [ClimX 공식 규정](https://ipl-uv.github.io/ClimX/#faq)",
        "",
        "## 서리일·열대야·가장 추운 밤",
        "",
    ]
    for period in MAIN_PERIODS:
        text.extend(
            [
                f"### {period.replace('-', '–')}",
                "",
                "| 보류 시나리오 | 서리일 V16→V17 | 열대야 V16→V17 | 가장 추운 밤 V16→V17 | 한파 지속일 변화 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for case in (*TRAIN_SCENARIOS, "평균"):
            subset = (case,) if case != "평균" else TRAIN_SCENARIOS
            scores = tuple(
                {
                    code: fmean(folds[field]["scores"][period][when][code] for field in subset)
                    for code in COLUMNS
                }
                for when in (BASELINE, mode)
            )
            before, after = scores
            details = " | ".join(
                f"{before[code]:.6f} → {after[code]:.6f} ({after[code]-before[code]:+.6f})"
                for code in TARGETS
            )
            text.append(f"| {SCENARIOS.get(case,case)} | {details} | {after['CSDI']-before['CSDI']:+.6f} |")
        text.append("")
    text.extend(
        [
            "## 세 보류 시나리오 전체 nNSE",
            "",
            "| 보류 시나리오 | 2100년 포함 V16 → V17 | 변화 | 2100년 제외 V16 → V17 | 변화 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for case in (*TRAIN_SCENARIOS, "평균"):
        subset = (case,) if case != "평균" else TRAIN_SCENARIOS
        parts = []
        for period in MAIN_PERIODS:
            before, after = (
                fmean(folds[field]["scores"][period][when]["nNSE"] for field in subset)
                for when in (BASELINE, mode)
            )
            parts.extend((f"{before:.8f} → {after:.8f}", f"{after-before:+.8f}"))
        text.append(f"| {SCENARIOS.get(case,case)} | " + " | ".join(parts) + " |")
    text.extend(
        [
            "",
            "## 원해상도 파일 검증",
            "",
            f"SSP2-4.5의 192×288 격자에서 {proof['rows']:,}행과 기후 지표 15개를 확인했다. "
            f"AR6 평가 격자 {proof['regional_application']['active_cells']:,}곳에 새 최저기온 예측을 적용했다. "
            "평가 권역 밖에는 V16 예측을 사용했다. "
            f"별도로 재계산한 {proof['independently_replayed_rows']:,}행은 최종 파일과 일치했다.",
            "",
            f"- [원해상도 Parquet]({NAME})",
            "- [공식 보류 검증 기록](V17-paired-validation.json)",
            "- [후보 비교 기록](V17-selection.json)",
            "- [파일 검증 기록](V17-file-verification.json)",
            "",
        ]
    )
    dest = out / "ClimX-V17-검증.md"
    pending = dest.with_suffix(".pending.md")
    pending.write_text("\n".join(text), encoding="utf-8")
    pending.replace(dest)


def pack(args, screen, selection):
    mode = args.mode or selection["selected"]
    if mode is None or selection["modes"][mode]["min_overall_gain"] <= TOL:
        raise ValueError("No tested daily minimum-temperature model improved both evaluation periods")
    measured = read(args.verification / "run.json")
    baseline = read(V16_OUTPUT / "V16-file-verification.json")
    previous = V16_OUTPUT / baseline["filename"]
    if digest(previous) != baseline["sha256"]:
        raise ValueError("The V16 Parquet does not match the previously verified file")
    forecast, audit, row, rows, config, runtime = collect(args.native, args.audit, screen, measured, mode)
    unaffected = v16_forecast(TEST_SCENARIO, rows).drop_vars(list(COLUMNS))
    native = xr.merge((unaffected, forecast), join="exact")[list(CLIMX_INDEX_COLUMNS)]
    comparison = xr.merge((unaffected.isel(lat=slice(row, row + len(audit.lat))), audit), join="exact")[
        list(CLIMX_INDEX_COLUMNS)
    ]
    if dict(native.sizes) != {"time": 86, "lat": len(LAT), "lon": len(LON)}:
        raise ValueError("V17 does not cover all official latitudes, longitudes, and years")
    np.testing.assert_allclose(native.lat, LAT, rtol=0.0, atol=1.0e-5)
    np.testing.assert_allclose(native.lon, LON, rtol=0.0, atol=1.0e-5)
    np.testing.assert_array_equal(native.time.dt.year.values, np.arange(2015, 2101))
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / NAME
    pending = destination.with_suffix(".partial.parquet")
    write_kaggle_submission_parquet(native, pending, compression="zstd")
    proof = verify_parquet(pending)
    counts = verify_changes(pending, previous, list(COLUMNS), (), native_regions().ravel())
    if not any(counts[code] for code in COLUMNS):
        raise ValueError("The selected daily minimum-temperature model produced no changes")
    proof.update(
        filename=NAME,
        selected=mode,
        target=TEST_SCENARIO,
        members=config["members"],
        v16_sha256=baseline["sha256"],
        regional_application=region_fingerprint(),
        independently_replayed_rows=verify_audit_rows(pending, comparison, row),
        changed_rows_from_v16=counts,
        validation_sha256=digest(args.verification / "run.json"),
        screened_validation_sha256=digest(args.screening / "run.json"),
        sources=config["sources_v17"],
        elapsed_seconds=runtime,
    )
    pending.replace(destination)
    record(args.out / "V17-file-verification.json", proof)
    record(args.out / "V17-selection.json", {**selection, "assembled": mode})
    shutil.copy2(args.verification / "run.json", args.out / "V17-paired-validation.json")
    report(args.out, measured, proof)
    print(
        f"{destination} {proof['rows']:,} rows {proof['independently_replayed_rows']:,} replayed SHA-256 {proof['sha256']}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    choose = commands.add_parser("choose")
    assemble = commands.add_parser("assemble")
    for item in (choose, assemble):
        item.add_argument("--screening", type=Path, required=True)
        item.add_argument("--out", type=Path, required=True)
    for item in ("native", "audit", "verification"):
        assemble.add_argument(f"--{item}", type=Path, required=True)
    assemble.add_argument("--mode")
    args = parser.parse_args()
    screened = read(args.screening / "run.json")
    selection = select(screened)
    if args.command == "choose":
        record(args.out, selection)
        print(selection["selected"])
        for name, values in selection["modes"].items():
            print(name, values["mean_delta"], values["minimum_fold_gain"])
    else:
        pack(args, screened, selection)


if __name__ == "__main__":
    main()
