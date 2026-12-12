"""Validate the paired experiments and package the full-resolution V7 forecast."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import xarray as xr

from run_v7 import BASENAME, HERE, OPTIONS, RAIN, V6, WORK, verify_parquet, write_json
from package_v3 import coordinates
from package_v5 import compare_parquets
from run_v5 import rnNSE, skill_summary


CASES = ("ssp126", "ssp370")
NAMES = {"ssp126": "SSP1-2.6", "ssp370": "SSP3-7.0"}
SETTINGS = ("target", "release", "resolution", "train", "forcing_only_training", "ancillary_training",
            "latitude_indices", "longitude_indices", "members", "batch", "tile_size", "daily_projection")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def file_digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def compare(validation_paths: list[Path], destination: Path) -> dict:
    baseline = read(WORK / "improvement-v6/paired-validation.json")["paired_scores"]["native"]
    mask, _ = rnNSE._decode_mask()
    folds = {}
    for directory in validation_paths:
        trial = read(directory / "run.json")
        config = trial["configuration"]
        case = config["target"]
        reference = WORK / "improvement-v6" / f"extended-{case}"
        previous = read(reference / "configuration.json")
        if any(config[name] != previous[name] for name in SETTINGS) or case in folds:
            raise ValueError(f"The paired experiment did not match V6: {case}")
        if config["reference_sha256"] != file_digest(reference / "configuration.json"):
            raise ValueError("The V6 validation inputs changed")
        for row in config["replay_rows"]:
            if not read(directory / f"tile-{row:03d}-verification.json")["exact_v6_replay"]:
                raise ValueError("Expected an exact replay of V6 daily rain")
        if not config["replay_rows"]:
            raise ValueError("There is no paired V6 replay")
        scores = trial["scores"]
        np.testing.assert_allclose([scores[V6][name] for name in baseline[case][V6]],
                                   list(baseline[case][V6].values()), rtol=0., atol=1e-12)
        values = {name: {**metrics, **skill_summary(metrics)} for name, metrics in scores.items()}
        sampled = mask[np.ix_(config["latitude_indices"], config["longitude_indices"])]
        folds[case] = {"scores": values, "members": config["members"], "elapsed_seconds": trial["elapsed_seconds"],
                       "land_cells": int(np.count_nonzero(sampled >= 0)),
                       "land_regions": len(np.unique(sampled[sampled >= 0])),
                       "exact_replay_rows": config["replay_rows"], "configuration": config}
    if set(folds) != set(CASES) or folds[CASES[0]]["scores"].keys() != folds[CASES[1]]["scores"].keys():
        raise ValueError("Expected matching variants in both native holdouts")
    matrices = [folds[case]["scores"] for case in CASES]
    averages = {
        name: {index: float(np.mean([matrix[name][index] for matrix in matrices])) for index in values}
        for name, values in matrices[0].items()
    }
    candidates = [name for name in averages if name in OPTIONS]
    improvements = {name: [matrix[name]["nNSE"] - matrix[V6]["nNSE"] for matrix in matrices]
                    for name in candidates}
    consistent = [name for name in candidates if min(improvements[name]) > 0.]
    chosen = max(consistent or candidates, key=lambda name: averages[name]["nNSE"])
    write_json(destination, {"holdouts": folds, "averages": averages, "selected": chosen,
                             "whole_score_deltas": improvements, "improved_in_both": chosen in consistent})
    for name, values in averages.items():
        change = values["nNSE"] - averages[V6]["nNSE"]
        print(f"{name} nNSE {values['nNSE']:.9f} ({change:+.9f}) rain {values['precipitation']:.9f}")
    print(f"Selected {chosen}")
    return read(destination)


def verify_replay(source: Path, audit: Path, variant: str, config: dict) -> dict:
    other = read(audit / "configuration.json")
    if (any(config[name] != other[name] for name in (*SETTINGS, "new_sources", "reference_sha256"))
            or other["rain_adjustments"][variant] != config["rain_adjustments"][variant]
            or not other["full_daily_replay"] or not other["tile_rows"]):
        raise ValueError("The independent full daily forecast used different conditions")
    cells = 0
    for row in other["tile_rows"]:
        stem = f"tile-{row:03d}"
        if not read(audit / f"{stem}-verification.json")["exact_v6_replay"]:
            raise ValueError("Audited full-weather calculation did not reproduce its V6 reference")
        with xr.open_dataset(audit / f"{stem}-{variant}.nc") as independently:
            with xr.open_dataset(source / f"{stem}-{variant}.nc") as actual:
                xr.testing.assert_equal(independently, actual)
                cells += actual.sizes["lat"] * actual.sizes["lon"]
    return {"grid_locations": cells, "years": 86, "indices": 15, "max_abs_error": 0.}


def report(comparison: dict, verified: dict) -> str:
    candidate = comparison["selected"]
    a, b = (comparison["averages"][name] for name in (V6, candidate))
    lines = [
        "# ClimX V7 검증", "",
        "일별 강수의 건조·강우 구간을 직전 지속 길이 1일, 2–3일, 4–7일, 8일 이상으로 나눴다. "
        "계절별 상태 지속 확률과 5일 이동합의 상위 강도 및 최대값을 공식 원해상도 학습 자료에서 구했다. "
        "격자별 계절 평균과 AR6 지역의 기후 반응을 함께 사용해 1 mm 전후의 일별 강수량과 폭우 구간의 일별 강도를 조정했다.", "",
        "## V6와 같은 조건에서 검증", "",
        "같은 두 보류 시나리오, 시나리오별 실현 48개, 원해상도 육지 격자 1,746개, 46개 AR6 지역을 사용했다. "
        "각 시나리오의 강수와 기온은 해당 검증의 학습에 사용하지 않았다. 아래 점수는 두 보류 시나리오의 평균이다.", "",
        "| 지표 | V6 | V7 | 변화 |", "|---|---:|---:|---:|",
    ]
    for index in (*RAIN, "precipitation", "nNSE"):
        label = {"precipitation": "강수 6개 평균", "nNSE": "전체 15개 평균"}.get(index, index)
        lines.append(f"| {label} | {a[index]:.6f} | {b[index]:.6f} | {b[index]-a[index]:+.6f} |")
    lines.extend(["", "| 보류 시나리오 | 강수 V6 | 강수 V7 | 전체 V6 | 전체 V7 |",
                  "|---|---:|---:|---:|---:|"])
    for case in CASES:
        before, after = (comparison["holdouts"][case]["scores"][name] for name in (V6, candidate))
        lines.append(f"| {NAMES[case]} | {before['precipitation']:.6f} | {after['precipitation']:.6f} | "
                     f"{before['nNSE']:.6f} | {after['nNSE']:.6f} |")
    regions = read(HERE / "regional-diagnostic.json")["holdouts"]
    lines.extend(["", "지역별 강수 지표 평균은 SSP1-2.6에서 "
                  f"{regions['ssp126']['evaluated_regions']}개 중 {regions['ssp126']['improved_regions']}개 지역, "
                  f"SSP3-7.0에서 {regions['ssp370']['evaluated_regions']}개 중 "
                  f"{regions['ssp370']['improved_regions']}개 지역에서 올랐다."])
    strength = "기본 강도" if candidate == "v7" else "완화 강도"
    lines.extend(["", f"두 보류 검증으로 {strength}를 선택했다. 두 시나리오에서 모두 향상된 후보를 먼저 고려했다. "
                  "Kaggle의 V7 공식 점수는 미측정이다.", "", "## 메인 트랙 파일 검증", ""])
    replay = verified["replay"]
    lines.extend([
        f"- {verified['rows']:,}행에서 전체 ID와 15개 공식 지표의 형식과 유한값을 검사했다.",
        f"- {verified['coordinates']}개 좌표의 Parquet 값이 타일 계산값과 정확히 일치했다.",
        f"- 격자 {replay['grid_locations']}곳에서 7개 일별 변수를 모두 다시 예측하고 86년치 지표 15개를 대조했다. "
        f"최대 절대 오차는 {replay['max_abs_error']:g}였다.",
        "- V6와 동일한 일별 기온 모델을 같은 실현으로 사용했다. Parquet에서 기온 지표 9개는 모든 행에서 일치했다.",
        f"- 전체 SSP2-4.5 예측은 실현 {verified['model']['members']}개의 공식 일별 지표를 동일 가중치로 평균했다.",
        f"- SHA-256 `{verified['sha256']}`", "",
        "[ClimX 공식 지표와 규정](https://ipl-uv.github.io/ClimX/#faq)", "",
    ])
    return "\n".join(lines)


def archive(delivery: Path, base: Path, reference: Path, verified: dict,
            evidence: list[Path], comparison: dict) -> None:
    target = delivery / "ClimX-V7-reproduction.zip"
    root = Path("ClimX-v7")
    with ZipFile(base) as old, ZipFile(target, "w", ZIP_DEFLATED) as bundle:
        steps = old.read("ClimX-v6/README.md").decode().split("```sh\n", 1)[1].splitlines()
        steps = steps[:next(i for i, command in enumerate(steps) if "improvement-v6/run_v6.py" in command)]
        for name in old.namelist():
            path = Path(name)
            relative = path.relative_to("ClimX-v6")
            if relative.name != "README.md" and relative.parts[0] != "evidence":
                bundle.writestr(str(root / relative), old.read(name))
        commands = [
            *steps,
            ".venv/bin/python improvement-v7/prepare_v7.py ssp126 ssp370 ssp585",
            "VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 "
            f".venv/bin/python improvement-v7/run_v7.py --reference reference-v6 --variants {comparison['selected']} "
            "--workers 4 --fresh-workers --full-weather --out run/native-v7",
            f".venv/bin/python improvement/verify_parquet.py run/native-v7/{BASENAME} --out run/verification.json",
        ]
        bundle.writestr(str(root / "README.md"), "\n".join([
            "# ClimX V7 daily precipitation emulator", "",
            "V7 trains seasonal, regional wet/dry run hazards and five-day storm tail statistics from native ClimX daily rain. "
            "It calibrates the daily rain before the organizer's index calculation. The full build recalculates all daily "
            "fields and the 15 official indices with the original V6 ensemble.", "",
            "Run from the extracted folder. The first stage downloads the official native and Lite inputs. "
            "The per-tile precipitation coefficients are fit during inference using the weather projected from the released forcings.", "",
            "```sh", *commands, "```", "", "[ClimX data and rules](https://ipl-uv.github.io/ClimX/#faq)", "",
        ]))
        for file in verified["model"]["new_sources"]:
            bundle.write(HERE / file, root / "improvement-v7" / file)
        for file in ("configuration.json", "emulator_parameters.npz"):
            bundle.write(reference / file, root / "reference-v6" / file)
        for entry in evidence:
            bundle.write(entry, root / "evidence" / entry.name)
    with ZipFile(target) as packed:
        if packed.testzip() is not None:
            raise ValueError("The V7 reproduction archive failed integrity verification")
        for name, sha in verified["model"]["new_sources"].items():
            if hashlib.sha256(packed.read(str(root / "improvement-v7" / name))).hexdigest() != sha:
                raise ValueError(f"V7 source mismatches the prediction record: {name}")
        for name, sha in verified["model"]["sources"].items():
            if hashlib.sha256(packed.read(str(root / name))).hexdigest() != sha:
                raise ValueError(f"V6 source mismatches the prediction record: {name}")


def deliver(args) -> None:
    run = read(args.source / "run.json")
    previous = read(args.reference / "run.json")
    comparison = read(args.comparison)
    config, chosen = run["configuration"], comparison["selected"]
    if config["variants"] != [chosen]:
        raise ValueError("Production did not use the validated weather calibration")
    replay = verify_replay(args.source, args.audit, chosen, config)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / BASENAME
    temporary = target.with_suffix(".part")
    shutil.copy2(args.source / BASENAME, temporary)
    verified = verify_parquet(temporary)
    if verified["sha256"] != run["file"]["sha256"]:
        raise ValueError("The copied prediction differs from the validated output")
    verified["filename"] = target.name
    reference = args.reference / "submission_climx_native_v6.parquet"
    if file_digest(reference) != previous["file"]["sha256"]:
        raise ValueError("The source V6 submission changed")
    verified.update(model=config, replay=replay, elapsed_seconds=run["elapsed_seconds"],
                    coordinates=coordinates(temporary, args.source, {**config, "strategies": [chosen]}),
                    changed_rows=compare_parquets(temporary, reference, RAIN),
                    parameters={path.name: file_digest(path)
                                for path in sorted(args.source.glob("tile-*-rain-parameters.npz"))})
    if len(verified["parameters"]) != len(config["tile_rows"]):
        raise ValueError("Some of the fitted tile parameters are missing")
    target_check = args.out / "V7-file-verification.json"
    report_path = args.out / "ClimX-V7-검증.md"
    write_json(target_check, verified)
    report_path.write_text(report(comparison, verified))
    records = [args.comparison, target_check, report_path, HERE / "regional-diagnostic.json"]
    archive(args.out, args.base_archive, args.reference, verified, records, comparison)
    temporary.replace(target)
    print(f"Verified {verified['rows']:,} rows, SHA-256 {verified['sha256']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    paired = commands.add_parser("compare")
    paired.add_argument("--validation", nargs="+", type=Path, required=True)
    paired.add_argument("--out", type=Path, required=True)
    package = commands.add_parser("deliver")
    for name in ("source", "reference", "audit", "comparison", "out", "base-archive"):
        package.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "compare":
        compare(args.validation, args.out)
    else:
        deliver(args)


if __name__ == "__main__":
    main()
