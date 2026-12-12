"""Deliver the native V6 forecast, paired checks, and a reproducible source archive."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from run_v6 import BASENAME, CLIMX_INDEX_COLUMNS, HERE, JOINT, RELEASE, WORK, verify_parquet, write_json
from compare_v6 import LITE_CASES, NATIVE_CASES
from package_v3 import SCENARIO_NAMES, UPSTREAM, coordinates
from package_v5 import compare_parquets


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def report(evidence: dict, checks: dict) -> str:
    native = evidence["paired_scores"]["native"]
    mean = evidence["averages"]["native"]
    effects = evidence["native_effects"]["average"]
    paired = effects["nNSE"]
    lines = [
        "# ClimX V6 검증",
        "",
        "## V5와 동일 조건에서 검증",
        "",
        "같은 두 보류 시나리오, 46개 AR6 지역에 걸친 원해상도 육지 격자 1,746개, "
        "시나리오별 48개 실현과 같은 공식 nNSE를 사용했다. 보류한 시나리오의 날씨와 강제력 학습 자료는 "
        "각 실험의 학습 시나리오에서 제외했다.",
        "",
        "| 보류 시나리오 | V5 | SSP5-8.5 원해상도만 추가 | 서리·여름일 보정만 | V6 두 변경 적용 | V6 변화 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, scores in (*native.items(), ("평균", mean)):
        a, c, b, d = (scores[name]["nNSE"] for name in ("v5", "data_only", "events_only", "v6"))
        name = SCENARIO_NAMES.get(key, key)
        lines.append(f"| {name} | {a:.6f} | {c:.6f} | {b:.6f} | {d:.6f} | {d-a:+.6f} |")
    lines += [
        "", "## 데이터와 일별 기온 보정의 기여",
        "",
        f"- V5에 원해상도 SSP5-8.5 날씨를 추가했을 때 평균 nNSE 변화는 {paired['data_without_events']:+.6f}였다.",
        f"- V5에 서리·여름일 보정만 적용했을 때 평균 변화는 {paired['events_without_data']:+.6f}였다.",
        f"- 원해상도 학습 자료를 추가한 상태에서 보정을 적용했을 때 평균 변화는 {paired['events_with_data']:+.6f}였다.",
        f"- 두 변경을 함께 적용한 평균 변화는 {paired['combined']:+.6f}였다. "
        f"두 효과의 상호작용은 {paired['interaction']:+.6f}였다.",
        "",
        "V6은 0°C 전후의 일 최저기온과 25°C 전후의 일 최고기온을 보정한다. "
        "예측한 일별 날씨를 주최 측 코드에 입력하고 각 실현의 지표를 같은 비율로 평균했다.",
        "",
    ]
    lines += [
        "| 지표 | V5에 보정만 추가 | 원해상도 자료를 추가한 뒤 보정 | V6의 V5 대비 변화 |",
        "|---|---:|---:|---:|",
    ]
    for index, title in (("FD", "서리일"), ("SU", "여름일")):
        change = effects[index]
        lines.append(
            f"| {title} ({index}) | {change['events_without_data']:+.6f} | "
            f"{change['events_with_data']:+.6f} | {change['combined']:+.6f} |"
        )
    lite = evidence["averages"]["lite"]
    lines += [
        "",
        f"경량 데이터에서는 동일한 학습 설정에서 기온 보정만 추가했고, 평균 nNSE는 "
        f"{lite['v5']['nNSE']:.6f}에서 {lite['events_only']['nNSE']:.6f}로 바뀌었다.",
        "",
        "## 원해상도 지표별 평균",
        "",
        "| 지표 | V5 | 데이터만 추가 | V6 | V6 변화 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in sorted(CLIMX_INDEX_COLUMNS, key=lambda index: mean["v6"][index] - mean["v5"][index], reverse=True):
        before, data_only, combined = (mean[arm][name] for arm in ("v5", "data_only", "v6"))
        lines.append(f"| {name} | {before:.6f} | {data_only:.6f} | {combined:.6f} | {combined-before:+.6f} |")
    lines += [
        "",
        "## 원해상도 메인 트랙용 파일",
        "",
        f"- `{BASENAME}`에 {checks['rows']:,}행과 공식 지표 15개가 들어 있다.",
        f"- 전체 행 ID와 형식, 유한값을 확인했다. 표본 좌표 {checks['verified_coordinates']}개의 Parquet 값이 계산 결과와 일치했다.",
    ]
    replay = checks["replay"]
    minute, second = divmod(round(checks["elapsed_seconds"]), 60)
    donor_summary = " · ".join(f"{case} {count}개" for case, count in checks["donor_sources"].items())
    lines += [
        f"- 격자 {replay['grid_locations']}곳을 일별 날씨부터 따로 재계산했다. "
        f"{replay['years']}년치 지표 {replay['indices']}개의 최대 절대 오차는 {replay['maximum_absolute_error']:g}였다.",
        f"- 전체 예측은 실현 {checks['model']['members']}개를 사용했다. 일별 유사 기후의 출처는 {donor_summary}다.",
        "- 메모리 사용량을 줄이기 위해 계산 구간을 나눴다. 표본에서 연도 묶음 크기를 바꿔도 15개 지표가 일치했다.",
        f"- 원해상도 예측 시작부터 Parquet 형식 검증까지 {minute}분 {second}초가 걸렸다. "
        "메모리 사용량을 조정하고 계산을 재개한 시간도 포함했다.",
        f"- SHA-256 `{checks['sha256']}`",
        "",
        "Kaggle의 V6 공식 점수는 미측정이다. [공식 규정](https://ipl-uv.github.io/ClimX/#faq)",
        "",
    ]
    return "\n".join(lines)


def readme(config: dict) -> str:
    commands = [
        "uv venv --python 3.11 .venv",
        "uv pip install --python .venv/bin/python -r requirements.txt",
        ".venv/bin/python download_lite.py",
        ".venv/bin/python improvement/download_native.py --with-validation",
        ".venv/bin/python improvement-v2/fetch_public_native.py ssp126",
        ".venv/bin/python improvement-v2/fetch_public_native.py ssp585",
        ".venv/bin/python improvement-v3/prepare_v3.py native ssp126 ssp370",
        ".venv/bin/python improvement-v4/prepare_thresholds.py native ssp126 ssp370",
        ".venv/bin/python improvement-v5/prepare_v5.py native ssp126 ssp370",
        ".venv/bin/python improvement-next/temperature_events.py native ssp126 ssp370",
        ".venv/bin/python improvement-v6/prepare_v6.py",
        "VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 "
        f".venv/bin/python improvement-v6/run_v6.py --reference reference-v5 --out run/native-v6 "
        "--workers 4 --index-years 20",
        f".venv/bin/python improvement/verify_parquet.py run/native-v6/{BASENAME} --out run/verification.json",
    ]
    return "\n".join([
        "# ClimX V6 daily weather emulator", "",
        "The native training scenarios are SSP1-2.6, SSP3-7.0, and SSP5-8.5. "
        "V6 forecasts all seven organizer weather variables first and calibrates daily frost and summer-day occurrence. "
        "The fifteen submitted indices are computed by the organizer functions and averaged over the same "
        f"{config['members']} equally weighted realizations.", "",
        f"ClimX data revision `{RELEASE}` and organizer code `{UPSTREAM}` are pinned.",
        "", "`reference-v5/` records the fixed resolution, ensemble size, and original weather calibration. "
        "The build below calculates every daily variable and official index for the SSP2-4.5 forecast.",
        "", "```sh", *commands, "```", "",
        "The archive includes the recorded scores and configurations for the matched V5 and V6 runs. "
        "To recompute the comparison from those records after installing the dependencies, run "
        "`.venv/bin/python improvement-v6/compare_v6.py --out paired-validation.json`.",
        "", "[ClimX rules and data](https://ipl-uv.github.io/ClimX/#faq)", "",
    ])


def bundle(path: Path, reference: Path, config: dict, evidence: list[tuple[Path, str]]) -> None:
    packages = {
        "improvement": ("annual_partitions.py", "climx_analog.py", "climx_native.py", "download_native.py", "verify_parquet.py"),
        "improvement-v2": ("fetch_public_native.py", "future_model.py", "future_runner.py", "native_inputs.py"),
        "improvement-v3": ("prepare_v3.py", "model_v3.py", "run_v3.py", "tile_cache.py"),
        "improvement-v4": ("run_v4.py", "calibrate_daily.py", "index_cache.py", "prepare_thresholds.py", "project_monthly.py"),
        "improvement-v5": ("run_v5.py", "calibrate_v5.py", "prepare_v5.py", "weather_moments.py"),
        "improvement-next": ("temperature_events.py",),
        "improvement-v6": ("assemble_v6.py", "run_v6.py", "prepare_v6.py", "verify_v6_replay.py", "compare_v6.py"),
    }
    run_records = [
        "improvement-v5/paired-validation-final.json",
        "improvement-next/thermal-trial-comparison.json",
        *(f"improvement-next/events-trial-{grid}-{case}/run.json"
          for grid, cases in (("native", NATIVE_CASES), ("lite", LITE_CASES)) for case in cases),
        *(f"improvement-v6/extended-{case}/run.json" for case in NATIVE_CASES),
    ]
    upstream = WORK / "improvement/reproduction/upstream"
    dependencies = (WORK / "improvement/reproduction/requirements.txt").read_text().rstrip() + "\nh5netcdf==1.3.0\n"
    lite = (WORK / "download_lite.py").read_text().replace('revision = curl_json(api)["sha"]', f'revision = "{RELEASE}"')
    root = Path("ClimX-v6")
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr(str(root / "README.md"), readme(config))
        archive.writestr(str(root / "requirements.txt"), dependencies)
        archive.writestr(str(root / "download_lite.py"), lite)
        for folder, filenames in packages.items():
            for name in filenames:
                archive.write(WORK / folder / name, root / folder / name)
        for record in run_records:
            archive.write(WORK / record, root / record)
        for file in sorted(upstream.rglob("*")):
            if file.is_file() and "__pycache__" not in file.parts:
                archive.write(file, root / "upstream" / file.relative_to(upstream))
        archive.write(reference / "configuration.json", root / "reference-v5/configuration.json")
        for origin, name in evidence:
            archive.write(origin, root / "evidence" / name)
    with ZipFile(path) as archive:
        if archive.testzip() or len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("The reproduction archive failed verification")
        for item, expected in config["sources"].items():
            if hashlib.sha256(archive.read(f"ClimX-v6/{item}")).hexdigest() != expected:
                raise ValueError(f"Source {item} differs from the native forecast")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--reference", required=True, type=Path)
    cli.add_argument("--delivery", required=True, type=Path)
    cli.add_argument("--comparison", required=True, type=Path)
    cli.add_argument("--replay", required=True, type=Path)
    args = cli.parse_args()
    run = read(args.source / "run.json")
    config, replay, paired = run["configuration"], read(args.replay), read(args.comparison)
    if replay["indices"] != 15 or replay["maximum_absolute_error"] > 5e-5:
        raise ValueError("An independent full-index replay is required")
    args.delivery.mkdir(parents=True, exist_ok=True)
    submission = args.delivery / BASENAME
    shutil.copy2(args.source / BASENAME, submission)
    checks = verify_parquet(submission)
    if checks["sha256"] != run["file"]["sha256"]:
        raise ValueError("The delivered forecast differs from the computed file")
    with np.load(args.source / "emulator_parameters.npz") as saved:
        assigned = saved["assignments"]
        if (assigned.shape != (86, config["members"]) or assigned.min() < 0 or
                assigned.max() >= len(saved["donor_sources"]) or np.any(np.diff(np.sort(assigned, axis=1), axis=1) == 0)):
            raise ValueError("Invalid forecast members in the saved native ensemble")
        sources, counts = np.unique(saved["donor_sources"], return_counts=True)
    previous = args.reference / "submission_climx_native_v5.parquet"
    checks.update(model=config, replay=replay, elapsed_seconds=run["elapsed_seconds"],
                  verified_coordinates=coordinates(submission, args.source, {**config, "strategies": [JOINT]}),
                  changed_rows=compare_parquets(submission, previous, CLIMX_INDEX_COLUMNS),
                  donor_sources={str(case): int(count) for case, count in zip(sources, counts, strict=True)})
    result = args.delivery / "V6-file-verification.json"
    notebook = args.delivery / "ClimX-V6-검증.md"
    write_json(result, checks)
    notebook.write_text(report(paired, checks))
    entries = [
        (args.comparison, "paired-validation.json"), (args.replay, "independent-replay.json"),
        (args.source / "configuration.json", "v6-configuration.json"),
        (args.source / "emulator_parameters.npz", "emulator_parameters.npz"),
        (HERE / "reference-replay.json", "v5-reference-replay.json"),
        (HERE / "standalone-replay.json", "standalone-replay.json"),
        (HERE / "global-temperature-diagnostic.json", "global-temperature-diagnostic.json"),
        (HERE / "native-region-diagnostic.json", "native-region-diagnostic.json"),
        (HERE / "scenario-coverage.json", "scenario-coverage.json"),
        (HERE / "partition-equivalence.json", "partition-equivalence.json"),
        (HERE / "ssp585-source-verification.json", "ssp585-source-verification.json"),
        (result, result.name), (notebook, notebook.name),
    ]
    bundle(args.delivery / "ClimX-V6-reproduction.zip", args.reference, config, entries)
    print(f"Verified {checks['rows']:,} rows, {checks['bytes']:,} bytes, SHA-256 {checks['sha256']}", flush=True)


if __name__ == "__main__":
    main()
