"""Deliver and verify the calibrated ClimX Parquet, evidence and reproduction sources."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow.parquet as pq

from prepare_thresholds import WORK
from climx_analog import RELEASE, write_json
from package_v3 import SCENARIO_NAMES, UPSTREAM, coordinates
from run_v4 import BASENAME
from verify_parquet import check as verify_parquet


METHODS = {
    "tasmin": "일 최저기온과 열대야",
    "tasmax": "일 최고기온과 결빙일",
    "pr": "일 강수량과 10mm 이상 강수일",
}
CALIBRATIONS = {
    "mean": "계절별 기온 평균 보정",
    "probability": "일별 임계값 발생 빈도 보정",
    "conservative": "작은 폭의 강수 발생 빈도 보정",
    "strong": "큰 폭의 강수 발생 빈도 보정",
    "seasonal-mean": "계절별 평균 기온 편향 보정",
    "seasonal-frequency": "계절별 임계값 빈도의 지속 편향 보정",
    "distribution": "계절별 기온 평균·분산을 함께 반영한 편향 보정",
}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def compare_parquets(current: Path, previous: Path) -> dict[str, int]:
    invariant = ("FD", "SU", "GSL", "CDD", "CWD")
    targets = ("TR", "ID", "R10mm")
    columns = ("row_id", *invariant, *targets)
    changes = dict.fromkeys(targets, 0)
    earlier = pq.ParquetFile(previous).iter_batches(columns=list(columns), batch_size=131072)
    later = pq.ParquetFile(current).iter_batches(columns=list(columns), batch_size=131072)
    for old, new in zip(earlier, later, strict=True):
        for position, name in enumerate(columns):
            before = old.column(position).to_numpy()
            after = new.column(position).to_numpy()
            if name in targets:
                changes[name] += int(np.count_nonzero(before != after))
            else:
                np.testing.assert_array_equal(before, after)
    if not all(changes.values()):
        raise ValueError("The submitted predictions must include all three verified changes")
    return changes


def model_readme(config: dict) -> str:
    cases = " ".join(config["train"])
    forcing = " ".join(config["forcing_only_training"])
    calibration = " ".join(f"{field}={method}" for field, method in config["comparison"]["v4"].items())
    index_years = config.get("reproduction_index_years", config["index_years"])
    commands = [
        "uv venv --python 3.11 .venv",
        "uv pip install --python .venv/bin/python -r requirements.txt",
        ".venv/bin/python download_lite.py",
        ".venv/bin/python improvement/download_native.py --with-validation",
        ".venv/bin/python improvement-v2/fetch_public_native.py ssp126",
        f".venv/bin/python improvement-v3/prepare_v3.py native {cases}",
        f".venv/bin/python improvement-v4/prepare_thresholds.py native {cases}",
        "VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 "
        f".venv/bin/python improvement-v4/run_v4.py native ssp245 --train {cases} "
        f"--extra-forcing {forcing} --calibration {calibration} --members {config['members']} "
        f"--tile {config['tile_size']} --batch {config['batch']} --index-years {index_years} --monthly-projection "
        "--workers 6 --out run/native-v4",
        f".venv/bin/python improvement/verify_parquet.py run/native-v4/{BASENAME} --out run/verification.json",
    ]
    return f"""# ClimX V4 daily calibration

The pipeline fits local calibration on public daily ClimX data and regenerates all seven
weather fields before applying the organizer's index functions. Each submitted index is the
unweighted mean across the same {config['members']} realizations. The code pins the ClimX
data revision to `{RELEASE}` and the organizer's index code to `{UPSTREAM}`.

The commands below build the submission without a prior result cache. The local delivery reused
official computations for indices whose daily inputs are mathematically identical, and independently
recomputed sampled grid cells using the full set of official index functions.

```sh
{chr(10).join(commands)}
```

[ClimX competition](https://ipl-uv.github.io/ClimX/) ·
[Pinned training data](https://huggingface.co/datasets/isp-uv-es/ClimX/tree/{RELEASE})
"""


def report(comparison: dict, file: dict) -> str:
    settings = comparison["calibrations"]
    choices = "\n".join(f"- {METHODS[field]}에 {CALIBRATIONS[method]}을 적용했다."
                        for field, method in settings.items())
    rows = []
    for case, result in comparison["comparison"].items():
        grid, name = case.split("/")
        dataset = "경량" if grid == "lite" else "원해상도 표본"
        before, after = result["before"], result["after"]
        rows.append(f"| {dataset} {SCENARIO_NAMES[name]} | {before['nNSE']:.5f} → {after['nNSE']:.5f} "
                    f"| {before['TR']:.5f} → {after['TR']:.5f} | {before['ID']:.5f} → {after['ID']:.5f} "
                    f"| {before['R10mm']:.5f} → {after['R10mm']:.5f} |")
    lines = []
    for resolution, scores in comparison["summary"].items():
        label = "경량" if resolution == "lite" else "원해상도 표본"
        lines.append(f"{label} 평균 nNSE는 {scores['before']['nNSE']:.5f}에서 {scores['after']['nNSE']:.5f}로 바뀌었다.")
    replay = file["replay"]
    minute, second = divmod(round(file["elapsed_seconds"]), 60)
    timing = "완료한 구간까지의 첫 실행과 재개 이후를 합친 실행 타이머" if "resume" in file else "실행 타이머"
    return f"""# ClimX V4 원해상도 제출 파일 검증

## 일별 날씨 보정

{choices}

같은 64개 실현에서 일별 날씨를 먼저 계산하고 주최 측 코드로 지표를 산출했다. 사용한 SSP1-2.6과 SSP3-7.0 원해상도 학습 파일은 V3와 같은 배포본이다. [공식 대회 규칙](https://ipl-uv.github.io/ClimX/#faq)

## 보류 검증 결과

| 가린 시나리오 | 전체 nNSE | 열대야 TR | 결빙일 ID | 10mm 이상 강수일 R10mm |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

{chr(10).join(lines)}

경량 검증은 64개 실현으로 계산했다. 원해상도 검증은 46개 AR6 지역에 걸친 고정 육지 격자 1,746개에서 48개 실현을 사용했다. 같은 시나리오·실현 수에서 V3 보정과 V4 보정을 비교했다. Kaggle 공식 점수는 미측정이다.

열대야 보정은 기온의 계절별 평균과 분산에서 편향을 추정하고, 같은 달에는 예측 연도 전체에 같은 보정을 적용한다. 결빙일은 0도 근처의 일 최고기온, 10mm 이상 강수일은 10mm 근처의 일 강수량을 조정했다. 열대야의 경량 점수는 시나리오별로 효과 방향이 달랐다. 원해상도에서는 두 보류 시나리오 모두에서 세 지표가 개선됐다.

## 제출 파일

- `{BASENAME}`, {file['rows']:,}행과 공식 지표 15개
- {file['bytes']:,}바이트, SHA-256 `{file['sha256']}`
- 전체 행 ID와 지표의 유한값을 확인했다. 원래 계산과 비교한 시공간 좌표 {file['verified_coordinates']}개가 정확히 일치했다.
- V3와 전체 행을 비교했다. 열대야 {file['changed_rows']['TR']:,}행, 결빙일 {file['changed_rows']['ID']:,}행, 10mm 이상 강수일 {file['changed_rows']['R10mm']:,}행의 값이 달라졌다. 원래 일별 입력을 사용한 지표 5개는 전체 값이 일치했다.
- 독립적으로 다시 계산한 격자 {replay['grid_locations']}곳의 {replay['years']}년치 지표 15개에서 최대 절대 오차는 {replay['maximum_absolute_error']:g}이었다.
- 원해상도 계산과 파일 검사의 {timing}는 {minute}분 {second}초를 기록했다.
"""


def pack(bundle: Path, source: Path, config: dict, evidence: list[Path]) -> None:
    groups = {
        "improvement": ("annual_partitions.py", "climx_analog.py", "climx_native.py", "download_native.py", "verify_parquet.py"),
        "improvement-v2": ("fetch_public_native.py", "future_model.py", "future_runner.py", "native_inputs.py"),
        "improvement-v3": ("model_v3.py", "prepare_v3.py", "run_v3.py", "tile_cache.py"),
        "improvement-v4": ("calibrate_daily.py", "index_cache.py", "prepare_thresholds.py", "project_monthly.py",
                           "run_v4.py", "verify_replay.py", "probability_diagnostic.py"),
    }
    upstream = WORK / "improvement/reproduction/upstream"
    deps = (WORK / "improvement/reproduction/requirements.txt").read_text().rstrip() + "\nh5netcdf==1.3.0\n"
    lite = (WORK / "download_lite.py").read_text().replace('revision = curl_json(api)["sha"]', f'revision = "{RELEASE}"')
    with ZipFile(bundle, "w", ZIP_DEFLATED) as zip:
        zip.writestr("ClimX-v4/README.md", model_readme(config))
        zip.writestr("ClimX-v4/requirements.txt", deps)
        zip.writestr("ClimX-v4/download_lite.py", lite)
        for folder, names in groups.items():
            for name in names:
                zip.write(WORK / folder / name, f"ClimX-v4/{folder}/{name}")
        for path in sorted(upstream.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                zip.write(path, Path("ClimX-v4/upstream") / path.relative_to(upstream))
        for path in (source / "configuration.json", source / "emulator_parameters.npz", *evidence):
            zip.write(path, f"ClimX-v4/evidence/{path.parent.name}-{path.name}")
    with ZipFile(bundle) as archive:
        if archive.testzip() is not None or len(set(archive.namelist())) != len(archive.namelist()):
            raise OSError("The reproduction archive did not pass verification")
        for file, digest in config["sources"].items():
            actual = hashlib.sha256(archive.read(f"ClimX-v4/{file}")).hexdigest()
            if actual != digest:
                raise ValueError(f"The archived source {file} differs from the projection")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("delivery", type=Path)
    cli.add_argument("--comparison", type=Path, required=True)
    cli.add_argument("--replay", type=Path, required=True)
    args = cli.parse_args()
    record = read(args.source / "run.json")
    config = record["configuration"]
    comparison = read(args.comparison)
    if comparison["calibrations"] != config["comparison"]["v4"]:
        raise ValueError("The evaluated calibration does not match the submission configuration")
    args.delivery.mkdir(parents=True, exist_ok=True)
    parquet = args.delivery / BASENAME
    shutil.copy2(args.source / BASENAME, parquet)
    checks = verify_parquet(parquet)
    if checks["sha256"] != record["file"]["sha256"]:
        raise ValueError("The delivery Parquet differs from the original projection")
    replay = read(args.replay)
    if replay["maximum_absolute_error"] > 1e-5 or replay["indices"] != 15:
        raise ValueError("The independent replay was not verified")
    checks.update({"verified_coordinates": coordinates(parquet, args.source, {**config, "strategies": ["v4"]}),
                   "model": config, "replay": replay, "elapsed_seconds": record["elapsed_seconds"]})
    earlier = WORK / "improvement-v3/native-final/submission_climx_native_v3.parquet"
    checks["changed_rows"] = compare_parquets(parquet, earlier)
    resume = args.source.parent / "native-resume.json"
    if resume.is_file():
        checks["resume"] = read(resume)
        checks["elapsed_seconds"] += checks["resume"]["previous_seconds"]
    with np.load(args.source / "emulator_parameters.npz") as parameters:
        assigned = parameters["assignments"]
        if assigned.shape != (86, config["members"]) or np.any(np.diff(np.sort(assigned, axis=1), axis=1) == 0):
            raise ValueError("Forecast members are repeated or missing")
    verification = args.delivery / "V4-file-verification.json"
    markdown = args.delivery / "ClimX-V4-검증.md"
    write_json(verification, checks)
    markdown.write_text(report(comparison, checks))
    evidence = [args.comparison, args.replay, verification, markdown,
                WORK / "improvement-v3/source-verification.json",
                WORK / "improvement-v4/threshold-reference-verification.json",
                WORK / "improvement-v4/invariant-threshold-verification.json",
                WORK / "improvement-v4/monthly-projection-verification.json",
                WORK / "improvement-v4/index-groups-verification.json",
                WORK / "improvement-v4/probability-diagnostic.json"]
    if resume.is_file():
        evidence.append(resume)
    settings = dict(config, reproduction_index_years=record.get("execution_index_years", config["index_years"]))
    pack(args.delivery / "ClimX-V4-reproduction.zip", args.source, settings, evidence)
    print(f"Verified {checks['rows']:,} rows and {checks['verified_coordinates']} sampled coordinates")
    print(checks["sha256"])


if __name__ == "__main__":
    main()
