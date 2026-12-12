"""Collect the matched validation comparisons and provenance for a V3 package."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import json


HERE=Path(__file__).resolve().parent
SCENARIOS=("ssp126","ssp370","ssp585")


def read(folder: str, file: str = "run.json") -> dict:
    return json.loads((HERE/folder/file).read_text())


def score(result: dict, strategy: str) -> float:
    return result["scores"][strategy]["summary"]["nNSE"]


def mean(table: dict[str, float]) -> float:
    if set(table)!=set(SCENARIOS):
        raise ValueError("The comparison needs all three independent scenario holdouts")
    return sum(table.values()) / len(table)


def assemble(strategy: str, provenance: Path) -> dict:
    lite=defaultdict(dict)
    for stage in ("screen","refine","scale"):
        for target in SCENARIOS:
            for name, row in read(f"lite-{stage}-{target}")["scores"].items():
                lite[name][target]=row["summary"]["nNSE"]
    lite_extra=read("lite-source-ablation-ssp585")["scores"]["cohort48"]["summary"]
    lite_full=read("lite-refine-ssp585")["scores"]["cohort48"]["summary"]
    weak=read("native-bridge-ssp126-joint24")
    source_one=read("native-source-ssp585-one")
    source_two=read("native-source-ssp585-two")
    native=read("native-test-126")
    baseline=json.loads((HERE.parent/"improvement-v2/ssp126-hybrid-check/run.json").read_text())
    baseline_24=read("ssp126-native-ensemble24")
    baseline_24_score=baseline_24["variant_scores"]["nNSE"]
    averages={name:mean(table) for name,table in lite.items() if len(table)==len(SCENARIOS)}
    labels={"legacy24":"기존 24개","cohort36":"36개","cohort48":"48개","cohort64":"64개",
            "cohort80":"80개","cohort96":"96개","gated64":"64개와 강수 보정"}
    values=", ".join(f"{label} {averages[name]:.5f}" for name,label in labels.items())
    rain_lite_delta=lite["joint48"]["ssp585"]-lite["cohort48"]["ssp585"]
    aerosol=json.loads((HERE/"aerosol_diagnostic.json").read_text())["holdouts"]
    shifts=[100*row["r10_probability"]["relative_change"] for row in aerosol.values()]
    remaining=json.loads((HERE/"remaining-errors.json").read_text())["holdouts"]
    weak_remaining=remaining["ssp126"]
    additional=(f"경량 보류 검증의 평균 nNSE는 {values}였다. "
                f"선택한 64개 구성은 96개 평균과 {averages['cohort96']-averages[strategy]:.5f} 차이였고, "
                f"SSP1-2.6에서는 {lite[strategy]['ssp126']:.5f}로 가장 높았다. "
                "이 구성은 예측 온난화가 학습 시나리오의 범위를 벗어날수록 일별 강수 보정 폭을 줄인다. "
                f"두 강수 발생 문턱을 따로 보정한 48개 구성은 SSP5-8.5에서 {abs(rain_lite_delta):.5f} 낮았다. "
                f"공간 에어로졸을 더한 경량 진단에서는 10 mm 이상 강수 발생 확률의 월별 RMSE가 "
                f"세 시나리오에서 {min(shifts):.2f}~{max(shifts):.2f}% 증가했다. "
                f"SSP1-2.6에서 평균 오차를 제거한 진단의 증가 폭은 열대야 일수 "
                f"{weak_remaining['TR']['change']:.4f}, 결빙일수 {weak_remaining['ID']['change']:.4f}였다. "
                "다음 실험은 계절별 열대야·결빙일과 10 mm 이상 강수일에 집중할 수 있다.")
    published=json.loads(provenance.read_text())
    return {
        "lite":dict(lite),
        "lite_mean":averages,
        "strategy":strategy,
        "native_to_lite":{
            "SSP1-2.6 원해상도 예측을 16×16로 평균한 보류 검증 (V2 12개 → V3 강수 보정 24개)":{
                "previous":baseline["variant_scores"]["nNSE"],"score":weak["summary"]["nNSE"],
            },
            "같은 SSP1-2.6 보류 검증 (V2 24개 → V3 강수 보정 24개)":{
                "previous":baseline_24_score,"score":weak["summary"]["nNSE"],
            },
            "SSP5-8.5 보류 검증에서 SSP1-2.6 원해상도 추가 (동일 V3 24개)":{
                "previous":source_one["summary"]["nNSE"],"score":source_two["summary"]["nNSE"],
                "before_components":source_one["summary"],"after_components":source_two["summary"],
            },
        },
        "native":{
            f"SSP1-2.6 실제 원해상도 정답 {native['sample_land_cells']:,}개 육지 셀 (V2 24개 → V3 48개)":{
                "previous":score(native,"legacy24"),"score":score(native,"cohort48"),
                "regions":native["sample_land_regions"],
            }
        },
        "lite_source_check":{"before":lite_extra,"after":lite_full},
        "remaining_mean_error_diagnostic":remaining,
        "native_source_sha256":published,
        "discussion":additional,
    }


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strategy")
    parser.add_argument("provenance",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    evidence=assemble(args.strategy,args.provenance)
    args.output.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
