"""Compare shortlisted daily weather and assemble the verified native V18 artifact."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

import numpy as np
import xarray as xr

from v18_reference import (
    ARCHIVE, CLIMX_INDEX_COLUMNS, OUTPUT, RAIN, REFERENCE, TEST_SCENARIO, THERMAL, TRAIN_SCENARIOS,
    compare, control, digest, read, record, tile_files,
)
from run_joint import FINAL
from package_threshold_weather import native_regions, verify_changes
from package_v8 import verify_audit_rows
from run_v7 import LAT, LON, verify_parquet, write_kaggle_submission_parquet

NAME = "submission_climx_native_v18.parquet"
V17_FILE = OUTPUT / "ClimX-V17" / "submission_climx_native_v17.parquet"
V17_VERIFY = OUTPUT / "ClimX-V17" / "V17-file-verification.json"
PERIODS = ("2015-2100", "2015-2099")


def metrics(result, model):
    """Return paired differences and raw overall scores, without leaderboard inference."""
    scores = {}
    for period in PERIODS:
        observations = {}
        for case, fold in result["folds"].items():
            forecast, baseline = fold["scores"][period][model], fold["scores"][period][REFERENCE]
            observations[case] = {"v17": baseline["nNSE"], "candidate": forecast["nNSE"],
                                  "delta": {key: forecast[key] - baseline[key] for key in baseline}}
        means = {key: fmean(entry["delta"][key] for entry in observations.values())
                 for key in observations[TRAIN_SCENARIOS[0]]["delta"]}
        scores[period] = {"cases": observations, "mean_delta": means,
                          "mean_rain_delta": fmean(means[key] for key in RAIN),
                          "mean_temperature_delta": fmean(means[key] for key in THERMAL),
                          "v17": fmean(entry["v17"] for entry in observations.values()),
                          "candidate": fmean(entry["candidate"] for entry in observations.values())}
    return scores


def score_runs(paths):
    found = {}
    for path in paths:
        archive = read(path / "run.json")
        if set(archive["folds"]) != set(TRAIN_SCENARIOS):
            raise ValueError(f"{path} does not include all three held-out scenarios")
        first = archive["folds"][TRAIN_SCENARIOS[0]]
        found[path.name] = {
            "seconds": archive["elapsed_seconds"],
            "land_cells": first["land_cells"],
            "regions": first["regions"],
            "modes": {name: metrics(archive, name) for name in first["scores"][PERIODS[0]] if name != REFERENCE},
        }
    return found


def temperature_support(output, rows):
    receipts = [read(output / f"tile-{row:03d}-v18.json") for row in rows]
    scores = {item["response_support_mean"] for item in receipts if item["active_cells"]}
    if len(scores) != 1:
        raise ValueError("The temperature tiles do not share one forcing path")
    return scores.pop()


def combined(thermal_folder, rain_folder, rain_mode, minimum_support):
    controls = read(ARCHIVE / "run.json")["configuration"]
    selected = {}
    for label, folder, name in (("thermal", thermal_folder, FINAL), ("rain", rain_folder, rain_mode)):
        if folder:
            completed = read(folder / "run.json")
            if set(completed["folds"]) != set(TRAIN_SCENARIOS):
                raise ValueError(f"Missing paired evaluation for {label}")
            selected[label] = (folder, name, completed)

    result = {"folds": {}, "selected": {}, "references": {}}
    for label, (path, mode, archive) in selected.items():
        result["selected"][label] = mode if label == "rain" else {
            "daily_temperature_modes": archive["configuration"][TRAIN_SCENARIOS[0]]["choices"],
            "forcing_support": archive["configuration"][TRAIN_SCENARIOS[0]]["use_forcing_support"],
            "minimum_support": minimum_support,
            "support_by_holdout": {},
        }
        result["references"][label] = digest(path / "run.json")
    for case, config in controls.items():
        rows = config["tile_rows"]
        fields = {}
        for label, (path, name, archive) in selected.items():
            trained = archive["configuration"][case]
            for key in ("train", "release", "members", "tile_rows", "latitude_indices", "longitude_indices"):
                if trained[key] != config[key]:
                    raise ValueError(f"{label} uses a different V17 configuration for {case}")
            if label == "thermal":
                coverage = temperature_support(path / case, rows)
                result["selected"][label]["support_by_holdout"][case] = coverage
                if coverage < minimum_support:
                    fields[label] = control(case, rows)[list(THERMAL)]
                    continue
            fields[label] = tile_files(path / case, name, rows)
        variants = {**fields, "v18": xr.merge(list(fields.values()), join="exact")}
        result["folds"][case] = compare(case, config, variants)
    result["summary"] = metrics(result, "v18")
    return result


def product(path, audit, mode):
    native_run = read(path / "run.json")["configuration"][TEST_SCENARIO]
    rerun = read(audit / "run.json")["configuration"][TEST_SCENARIO]
    step = native_run["tile_size"]
    rows = list(range(0, len(LAT), step))
    if (native_run["tile_rows"] != rows or native_run["train"] != list(TRAIN_SCENARIOS)
            or native_run["members"] != 64 or not native_run["official"]
            or len(rerun["tile_rows"]) != 1 or rerun["index_years_used"] == native_run["index_years_used"]):
        raise ValueError("A full native forecast and a different-partition replay are required")
    matching = ("v18_sources", "train", "release", "members", "v17_input")
    if any(rerun[key] != native_run[key] for key in matching):
        raise ValueError("The independent replay uses different prediction inputs")
    for settings in ("choices", "use_forcing_support", "modes"):
        if rerun.get(settings) != native_run.get(settings):
            raise ValueError("The independent replay uses different model settings")
    source = path / TEST_SCENARIO
    proof = [read(source / f"tile-{row:03d}-v18.json") for row in rows]
    if sum(item["active_cells"] for item in proof) != int(native_regions().sum()):
        raise ValueError("The model did not cover every AR6 evaluation cell")
    row = rerun["tile_rows"][0]
    folder = audit / TEST_SCENARIO
    audit_proof = read(folder / f"tile-{row:03d}-v18.json")
    if not audit_proof["exact_v17_replay"]:
        raise ValueError("The official replay could not reproduce V17")
    rechecked = tile_files(folder, mode, [row])
    xr.testing.assert_equal(tile_files(source, mode, [row]), rechecked)
    return tile_files(source, mode, rows), rechecked, row, rows, native_run


def report(destination, pipeline, proof):
    ran = pipeline["summary"]
    model = pipeline["selected"]
    headers = [
        "# ClimX 원해상도 V18", "",
        "공식 학습 시나리오 세 개를 하나씩 통째로 보류했다. V17과 동일한 AR6 46개 권역의 육지 격자 "
        "1,746개, 실현값 48개, 공식 nNSE로 비교했다. 연간 지표는 일별 예측으로부터 계산했다. "
        "[ClimX 공식 규정](https://ipl-uv.github.io/ClimX/#faq)", "",
    ]
    if "thermal" in model:
        words = {"v17": "V17 일별 예측", "seasonal-location": "계절별 장기 평균 보정",
                 "paired-forcing-response": "시나리오 간 온난화 반응 보정",
                 "paired-forcing-conservative": "완만한 온난화 반응 보정", "daily-persistence": "일별 기온 지속성 보정"}
        names = ("일 최저기온", "일 평균기온", "일 최고기온")
        heads = model["thermal"]["daily_temperature_modes"]
        headers.extend(["| 변수 | 채택한 예측 |", "|---|---|",
                        *(f"| {name} | {words[method]} |" for name, method in zip(names, heads, strict=True)), ""])
        if model["thermal"]["forcing_support"]:
            headers.extend(["허용된 학습 시나리오의 온난화 범위를 벗어나면 기온 보정 크기를 줄였다.", ""])
        if model["thermal"]["minimum_support"]:
            percent = round(model["thermal"]["minimum_support"] * 100)
            headers.extend([f"예측 온난화 경로가 학습 범위에 얼마나 들어오는지 연도별로 계산했다. 기간 평균이 "
                            f"{percent}% 미만이면 V17 일별 기온 예측을 사용했다.", ""])
    if "rain" in model:
        action = {"wet-transition": "건조일과 강우일이 이어지는 빈도를 보정했다.",
                  "wet-and-storm": "건조·강우 상태 전이와 폭우 강도를 보정했다."}
        headers.extend([action[model["rain"]], ""])
    lines = [
        *headers,
        "## 보류 시나리오 전체 점수", "",
        "| 시나리오 | 2100년 포함 V17 → V18 | 변화 | 2100년 제외 V17 → V18 | 변화 |",
        "|---|---:|---:|---:|---:|",
    ]
    for case in TRAIN_SCENARIOS:
        x, y = (ran[key]["cases"][case] for key in PERIODS)
        lines.append(f"| {case.upper()} | {x['v17']:.8f} → {x['candidate']:.8f} | {x['delta']['nNSE']:+.8f} | "
                     f"{y['v17']:.8f} → {y['candidate']:.8f} | {y['delta']['nNSE']:+.8f} |")
    x, y = (ran[key] for key in PERIODS)
    lines.append(f"| 평균 | {x['v17']:.8f} → {x['candidate']:.8f} | {x['mean_delta']['nNSE']:+.8f} | "
                 f"{y['v17']:.8f} → {y['candidate']:.8f} | {y['mean_delta']['nNSE']:+.8f} |")
    lines.extend(["", "## 지표별 보류 평균 변화", "", "| 지표 | 2100년 포함 | 2100년 제외 |", "|---|---:|---:|"])
    for name in CLIMX_INDEX_COLUMNS:
        lines.append(f"| {name} | {x['mean_delta'][name]:+.8f} | {y['mean_delta'][name]:+.8f} |")
    recorded = destination.parent / "V18-screening.json"
    if recorded.is_file():
        candidates = (
            ("thermal-validation", "seasonal-location", "계절별 평균 기온 보정"),
            ("thermal-validation", "paired-forcing-response", "지역별 온난화 반응 보정"),
            ("thermal-validation", "paired-forcing-conservative", "완만한 온난화 반응 보정"),
            ("joint-support-validation", FINAL, "온난화 범위에 따라 연도별 기온 보정 조정"),
            ("rain-validation", "wet-transition", "건조·강우 상태 전이 보정"),
            ("rain-validation", "wet-and-storm", "건조·강우 상태 전이와 폭우 보정"),
        )
        blocks = read(recorded)
        lines.extend(["", "## 검토한 후보", "",
                      "| 후보 | 2100년 포함 전체 변화 | 2100년 제외 전체 변화 |",
                      "|---|---:|---:|"])
        for experiment, mode, title in candidates:
            tested = blocks.get(experiment, {}).get("modes", {}).get(mode)
            if tested:
                inc, exc = (tested[period]["mean_delta"]["nNSE"] for period in PERIODS)
                lines.append(f"| {title} | {inc:+.8f} | {exc:+.8f} |")
        lines.extend(["", "- [후보별 보류 검증 기록](V18-screening.json)"])
    if proof:
        lines.extend([
            "", "## 원해상도 파일", "",
            f"SSP2-4.5의 192×288 격자에서 {proof['rows']:,}행을 검사했다. "
            f"별도로 계산한 {proof['independently_replayed_rows']:,}행이 제출 파일과 일치했다.", "",
            f"- [제출용 Parquet]({NAME})",
            "- [보류 검증 수치](V18-paired-validation.json)",
            "- [파일 검증 기록](V18-file-verification.json)",
        ])
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def assemble(args, backtest):
    verification = read(V17_VERIFY)
    if digest(V17_FILE) != verification["sha256"]:
        raise ValueError("The V17 reference file does not match its receipt")
    fitted, replayed, native_meta = [], [], {}
    row, rows = None, None
    config = [("thermal", args.thermal_native, args.thermal_audit, FINAL),
              ("rain", args.rain_native, args.rain_audit, args.rain_mode)]
    for branch, actual, audit, name in config:
        if actual:
            fields, proof, offset, included, settings = product(actual, audit, name)
            if row is not None and (offset != row or included != rows):
                raise ValueError("The components must cover the same native and replay geometry")
            row, rows = offset, included
            fitted.append(fields)
            replayed.append(proof)
            native_meta[branch] = settings
    if not fitted or set(native_meta) != set(backtest["selected"]):
        raise ValueError("Select the same model for the paired validation and native forecast")
    temperature = backtest["selected"].get("thermal")
    if temperature:
        settings = native_meta["thermal"]
        if (settings["choices"] != temperature["daily_temperature_modes"]
                or settings["use_forcing_support"] != temperature["forcing_support"]):
            raise ValueError("The thermal options differ between validation and assembly")
        support = temperature_support(args.thermal_native / TEST_SCENARIO, rows)
        if support < temperature["minimum_support"]:
            raise ValueError("The target falls outside the calibrated forcing range")
    base = control(TEST_SCENARIO, rows)
    revised = xr.merge(fitted, join="exact")
    columns = list(revised)
    native = xr.merge((base.drop_vars(columns), revised), join="exact")[list(CLIMX_INDEX_COLUMNS)]
    evidence = xr.merge((base.drop_vars(columns).isel(lat=slice(row, row + len(replayed[0].lat))), *replayed),
                        join="exact")[list(CLIMX_INDEX_COLUMNS)]
    np.testing.assert_allclose(native.lat, LAT, rtol=0., atol=1e-5)
    np.testing.assert_allclose(native.lon, LON, rtol=0., atol=1e-5)
    np.testing.assert_array_equal(native.time.dt.year, np.arange(2015, 2101))
    target = args.out / NAME
    pending = target.with_suffix(".partial.parquet")
    write_kaggle_submission_parquet(native, pending, compression="zstd")
    proof = verify_parquet(pending)
    revised_count = verify_changes(pending, V17_FILE, columns, (), native_regions().ravel())
    if not any(revised_count.values()):
        raise ValueError("The V18 forecast did not change any evaluated cells")
    proof.update(
        filename=NAME, members=64, target=TEST_SCENARIO, selected=backtest["selected"],
        v17_sha256=verification["sha256"], independently_replayed_rows=verify_audit_rows(pending, evidence, row),
        changed_rows_from_v17=revised_count, paired_validation_sha256=digest(args.out / "V18-paired-validation.json"),
    )
    pending.replace(target)
    record(args.out / "V18-file-verification.json", proof)
    return proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("screen", "compare", "assemble"))
    p.add_argument("--runs", nargs="+", type=Path)
    p.add_argument("--thermal-validation", type=Path)
    p.add_argument("--rain-validation", type=Path)
    p.add_argument("--minimum-support", type=float, default=0.)
    p.add_argument("--rain-mode", choices=("wet-transition", "wet-and-storm"), default="wet-transition")
    p.add_argument("--thermal-native", type=Path)
    p.add_argument("--thermal-audit", type=Path)
    p.add_argument("--rain-native", type=Path)
    p.add_argument("--rain-audit", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.action == "screen":
        result = score_runs(args.runs)
        record(args.out / "V18-screening.json", result)
        for name, groups in result.items():
            print(name, groups["land_cells"], groups["regions"],
                  {key: [round(value[p]["mean_delta"]["nNSE"], 8) for p in PERIODS]
                   for key, value in groups["modes"].items()})
        return
    if not (args.thermal_validation or args.rain_validation):
        p.error("Select at least one daily model with paired validation")
    result = combined(args.thermal_validation, args.rain_validation, args.rain_mode, args.minimum_support)
    record(args.out / "V18-paired-validation.json", result)
    proof = assemble(args, result) if args.action == "assemble" else None
    report(args.out / "ClimX-V18-검증.md", result, proof)
    if proof:
        print(f"{args.out / NAME} {proof['rows']:,} rows, SHA-256 {proof['sha256']}")


if __name__ == "__main__":
    main()
