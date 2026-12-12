"""Write the paired-fold and native verification record for the packaged V12."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from statistics import fmean

from run_v12 import CALENDAR, RAIN, RECENT, TRAIN_SCENARIOS, digest, read

SCENARIOS = dict(zip(TRAIN_SCENARIOS, ("SSP1-2.6", "SSP3-7.0", "SSP5-8.5"), strict=True))
INDEX_NAMES = {"Rx5day": "5일 최대 강수량", "CDD": "연속 건조일", "CWD": "연속 강우일",
               "R95p": "매우 강한 날의 강수량", "R10mm": "10 mm 이상 강수일", "SDII": "강우일 평균 강수 강도"}
NAMES = {"v11": "V11", RECENT: "과거 강수 추가", CALENDAR: "과거 강수와 권역별 우기 전환"}


def changes(scores, method, field):
    return fmean(fold[method][field] - fold["v11"][field] for fold in scores.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    validation = read(args.validation)
    artifact = read(args.out / "V12-file-verification.json")
    candidate = validation["selected"]
    if digest(args.validation) != artifact["validation_sha256"] or candidate != artifact["candidate"]:
        raise ValueError("The validated forecast must match the published file")
    scores = validation["scores"]
    methods = tuple(scores["ssp370"])
    lines = [
        "# ClimX V12 검증", "",
        "1985–2014년 공식 강수 자료를 추가했다. 예측 온난화 수준과 가까운 과거 해가 강수 빈도, 건조·강우 지속, 폭우 보정에 더 반영된다. 일별 강수에 보정한 뒤 공식 지표를 계산하고 실현값에 같은 비중을 줬다. [ClimX 공식 규정](https://ipl-uv.github.io/ClimX/#faq)",
        "", "## V11과 같은 세 보류 조건", "",
        "보류 시나리오를 하나씩 학습에서 제외했다. V11과 동일한 원해상도 육지 격자 1,746곳, AR6 권역 46개, 일별 실현값 48개를 사용했다. 공식 지역 가중치로 nNSE를 계산했다.", "",
        "| 후보 | SSP1-2.6 | SSP3-7.0 | SSP5-8.5 | 전체 평균 | V11 대비 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        values = [scores[name][method]["nNSE"] for name in TRAIN_SCENARIOS]
        delta = changes(scores, method, "nNSE")
        lines.append(f"| {NAMES[method]} | " + " | ".join(f"{n:.6f}" for n in values)
                     + f" | {fmean(values):.6f} | {delta:+.6f} |")
    lines.extend(["", validation["selection_reason_ko"], "",
                  "## 선택한 후보의 강수 지표", "",
                  "| 지표 | V11 평균 | V12 평균 | 변화 |", "|---|---:|---:|---:|"])
    for index in (*RAIN, "rain_average"):
        v11 = fmean(fold["v11"][index] for fold in scores.values())
        v12 = fmean(fold[candidate][index] for fold in scores.values())
        label = "강수 6개 평균" if index == "rain_average" else f"{INDEX_NAMES[index]} ({index})"
        lines.append(f"| {label} | {v11:.6f} | {v12:.6f} | {v12-v11:+.6f} |")
    downturns = [f"{INDEX_NAMES[name]} {scores['ssp585'][candidate][name] - scores['ssp585']['v11'][name]:+.6f}"
                 for name in RAIN if scores["ssp585"][candidate][name] < scores["ssp585"]["v11"][name]]
    if downturns:
        lines.extend(["", "SSP5-8.5 보류에서는 " + ", ".join(downturns) + "의 하락이 있었다."])
    regional = validation.get("regional_validation")
    if regional:
        counts = ", ".join(f"{SCENARIOS[case]} {number}곳" for case, number in regional["improving_ar6_regions"].items())
        center = regional["mean_rain_nNSE_delta_from_v11"]["australia_central"]
        north = regional["mean_rain_nNSE_delta_from_v11"]["australia_north"]
        lines.extend(["", f"AR6 권역 46곳 중 강수 평균이 오른 곳은 {counts}이었다. "
                      f"호주 북부와 내륙 두 권역의 세 조건 평균 변화는 각각 {north:+.6f}점과 {center:+.6f}점이었다."])
    lines.extend([
        "", "## 원해상도 SSP2-4.5", "",
        f"192×288 격자, 2015–2100년, 일별 실현값 {artifact['members']}개에서 산출한 지표를 담았다. "
        f"{artifact['rows']:,}행의 ID, 지표 15개의 형식과 값 범위를 검사했다. "
        f"시간 구간을 바꿔 독립적으로 계산한 {artifact['independently_replayed_rows']:,}행이 파일과 일치했다.",
        "", f"- [원해상도 Parquet]({artifact['filename']})",
        "- [보류 검증 원본](V12-paired-validation.json)",
        "- [파일 검증 원본](V12-file-verification.json)", "",
    ])
    shutil.copy2(args.validation, args.out / "V12-paired-validation.json")
    pending = args.out / "ClimX-V12-검증.tmp"
    pending.write_text("\n".join(lines))
    pending.replace(args.out / "ClimX-V12-검증.md")


if __name__ == "__main__":
    main()
