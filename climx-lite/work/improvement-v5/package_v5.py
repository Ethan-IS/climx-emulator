"""Deliver the complete ClimX V5 forecast and its verification evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from run_v5 import BASENAME, CLIMX_INDEX_COLUMNS, Comparison, RELEASE, WORK, verify_parquet, write_json
from package_v3 import SCENARIO_NAMES, UPSTREAM, coordinates


LABELS = {
    "wet-frequency": "1mm 전후 일 강수량을 조정해 비 오는 날의 빈도를 맞췄다.",
    "persistence": "전날의 강수 여부에 따라 1mm 전후 일 강수량을 다르게 조정해 강수일의 빈도와 지속을 함께 보정했다.",
    "wet-intensity": "월별 강수일 평균 강도에 맞춰 1mm 이상의 일 강수량을 조정했다.",
    "storm-excess": "강수일의 10mm 초과량을 월별로 보정했다.",
    "cold-tail": "월별로 가장 추운 사흘의 기온을 기준 삼아 일 최저기온 분포의 낮은 쪽을 보정했다.",
    "warm-tail": "월별로 가장 더운 사흘의 기온을 기준 삼아 일 최고기온 분포의 높은 쪽을 보정했다.",
}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def compare_parquets(v5: Path, v4: Path, modified: tuple[str, ...]) -> dict[str, int]:
    old, new = pq.ParquetFile(v4), pq.ParquetFile(v5)
    schema = pa.schema([("row_id", pa.int64()), *[(name, pa.float64()) for name in CLIMX_INDEX_COLUMNS]])
    if old.schema_arrow.remove_metadata() != schema or new.schema_arrow.remove_metadata() != schema:
        raise ValueError("Expected the published ClimX row and variable types")
    changes = dict.fromkeys(CLIMX_INDEX_COLUMNS, 0)
    before = old.iter_batches(batch_size=131072)
    after = new.iter_batches(batch_size=131072)
    for old_rows, new_rows in zip(before, after, strict=True):
        np.testing.assert_array_equal(old_rows.column(0).to_numpy(), new_rows.column(0).to_numpy())
        for i, name in enumerate(CLIMX_INDEX_COLUMNS, 1):
            a, b = old_rows.column(i).to_numpy(), new_rows.column(i).to_numpy()
            if name not in modified:
                np.testing.assert_array_equal(a, b)
            changes[name] += int(np.count_nonzero(a != b))
    if not any(changes.values()):
        raise ValueError("V5 and V4 predictions contain identical values")
    return changes


def readme(options: list[str], members: int, index_years: int) -> str:
    name = "+".join(options)
    commands = [
        "uv venv --python 3.11 .venv",
        "uv pip install --python .venv/bin/python -r requirements.txt",
        ".venv/bin/python download_lite.py",
        ".venv/bin/python improvement/download_native.py --with-validation",
        ".venv/bin/python improvement-v2/fetch_public_native.py ssp126",
        ".venv/bin/python improvement-v3/prepare_v3.py native ssp126 ssp370",
        ".venv/bin/python improvement-v4/prepare_thresholds.py native ssp126 ssp370",
        ".venv/bin/python improvement-v5/prepare_v5.py native ssp126 ssp370",
        "VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 "
        f".venv/bin/python improvement-v5/run_v5.py --reference reference-v4 --variants {name} "
        f"--workers 6 --index-years {index_years} --full-indices --out run/native-v5",
        f".venv/bin/python improvement/verify_parquet.py run/native-v5/{BASENAME} --out run/verification.json",
    ]
    return "\n".join([
        "# ClimX V5 native forecast", "",
        f"The model generates all seven daily fields for {members} equally weighted realizations and "
        "uses the organizer's code to calculate the fifteen annual indices.", "",
        f"V5 uses weather calibration `{name}`. Training uses organizer-provided native SSP1-2.6 and SSP3-7.0. "
        "Additional Lite SSP5-8.5 input is used in the climate forcing fit, as in V4.", "",
        f"ClimX data revision `{RELEASE}` and organizer index code `{UPSTREAM}` are pinned.", "",
        "`reference-v4/` contains the fixed configuration and donor assignments for V4. The full build "
        "below recomputes all fifteen indices from the daily weather.", "",
        "```sh", *commands, "```", "",
        "[ClimX competition rules](https://ipl-uv.github.io/ClimX/#faq)", "",
    ])


def report(comparisons: dict, checks: dict) -> str:
    name = comparisons["selected"]
    settings = checks["model"]
    measures = comparisons["averages"]
    lines = ["# ClimX V5 검증", "", "## 적용한 일별 날씨 보정", ""]
    lines.extend(f"- {LABELS[option]}" for option in settings["comparison"]["v5"])
    lines += [
        "", "## V4와 동일 조건에서 검증",
        "", "| 검증 데이터 | V4 nNSE | V5 nNSE | 변화 |", "|---|---:|---:|---:|",
    ]
    for scope, fold in comparisons["folds"].items():
        grid, scenario = scope.split("/")
        label = f"{'원해상도 표본' if grid == 'native' else '경량'} {SCENARIO_NAMES[scenario]}"
        a = fold["scores"]["v4"]["indices"]["nNSE"]
        b = fold["scores"][name]["indices"]["nNSE"]
        lines.append(f"| {label} | {a:.6f} | {b:.6f} | {b-a:+.6f} |")
    for grid in ("native", "lite"):
        a, b = (measures[grid][version]["nNSE"] for version in ("v4", name))
        label = "원해상도 평균" if grid == "native" else "경량 평균"
        lines.append(f"| **{label}** | **{a:.6f}** | **{b:.6f}** | **{b-a:+.6f}** |")
    lines += [
        "", "시나리오 전체를 번갈아 가리고 V4와 같은 학습·강제력 입력, 격자와 실현을 사용했다. "
        "원해상도는 46개 AR6 육지 지역의 격자 1,746개와 48개 실현, 경량은 64개 실현으로 비교했다.",
        "", "지역별로 유효한 지표의 점수 변화를 평균했을 때 SSP1-2.6의 30개 지역과 SSP3-7.0의 "
        "44개 지역에서 점수가 올랐다.",
        "", "강수 지속과 강수일 강도를 함께 맞추는 보정도 시험했다. 최종 조합은 두 원해상도 시나리오에서 "
        "모두 개선됐고 경량 평균도 소폭 상승했다. 경량 SSP5-8.5에서는 점수가 소폭 하락했다.",
        "", "후보 선택에는 이 보류 검증을 사용했다. Kaggle의 V5 점수는 미측정이다.",
        "", "## 원해상도 지표별 결과", "",
        "| 지표 | V4 평균 | V5 평균 | 변화 |", "|---|---:|---:|---:|",
    ]
    previous, selected = (measures["native"][version] for version in ("v4", name))
    for index in sorted(CLIMX_INDEX_COLUMNS, key=lambda key: selected[key] - previous[key], reverse=True):
        lines.append(f"| {index} | {previous[index]:.6f} | {selected[index]:.6f} | {selected[index]-previous[index]:+.6f} |")
    minutes, seconds = divmod(round(checks["elapsed_seconds"]), 60)
    replay = checks["replay"]
    lines += [
        "", "## Kaggle 메인 트랙용 파일", "",
        f"- `{BASENAME}`에 {checks['rows']:,}행과 공식 지표 15개가 들어 있다.",
        f"- 전체 행 ID와 형식, 지표의 유한값을 확인했다. Parquet 좌표 {checks['verified_coordinates']}개가 원래 계산과 일치했다.",
        "- 연속 건조일, 연속 강수일, 10mm 이상 강수일과 생육 기간 지표는 전 격자에서 V4와 일치했다.",
        f"- 격자 {replay['grid_locations']}개를 일별 날씨부터 따로 재계산했다. "
        f"{replay['years']}년치 지표 15개의 최대 절대 오차는 {replay['maximum_absolute_error']:g}이었다.",
        f"- {settings['members']}개 실현을 사용한 원해상도 계산과 파일 검사 시간은 {minutes}분 {seconds}초였다.",
        f"- SHA-256 `{checks['sha256']}`",
        "", "[공식 대회 규칙과 자료](https://ipl-uv.github.io/ClimX/#faq)", "",
    ]
    return "\n".join(lines)


def pack(destination: Path, reference: Path, configuration: dict, evidence: list[tuple[Path, str]]) -> None:
    groups = {
        "improvement": ("annual_partitions.py", "climx_analog.py", "climx_native.py", "download_native.py", "verify_parquet.py"),
        "improvement-v2": ("fetch_public_native.py", "future_model.py", "future_runner.py", "native_inputs.py"),
        "improvement-v3": ("model_v3.py", "prepare_v3.py", "run_v3.py", "tile_cache.py", "remaining_errors.py"),
        "improvement-v4": ("calibrate_daily.py", "index_cache.py", "prepare_thresholds.py", "project_monthly.py", "run_v4.py"),
        "improvement-v5": ("calibrate_v5.py", "weather_moments.py", "prepare_v5.py", "run_v5.py", "verify_v5_replay.py", "diagnose_v4.py"),
    }
    upstream = WORK / "improvement/reproduction/upstream"
    dependencies = (WORK / "improvement/reproduction/requirements.txt").read_text().rstrip() + "\nh5netcdf==1.3.0\n"
    lite = (WORK / "download_lite.py").read_text().replace('revision = curl_json(api)["sha"]', f'revision = "{RELEASE}"')
    with ZipFile(destination, "w", ZIP_DEFLATED) as bundle:
        root = Path("ClimX-v5")
        bundle.writestr(str(root / "README.md"), readme(configuration["comparison"]["v5"], configuration["members"],
                                                       configuration["index_years"]))
        bundle.writestr(str(root / "requirements.txt"), dependencies)
        bundle.writestr(str(root / "download_lite.py"), lite)
        for folder, files in groups.items():
            for file in files:
                bundle.write(WORK / folder / file, root / folder / file)
        for file in sorted(upstream.rglob("*")):
            if file.is_file() and "__pycache__" not in file.parts:
                bundle.write(file, root / "upstream" / file.relative_to(upstream))
        for name in ("configuration.json", "emulator_parameters.npz"):
            bundle.write(reference / name, root / "reference-v4" / name)
        for path, name in evidence:
            bundle.write(path, root / "evidence" / name)
    with ZipFile(destination) as bundle:
        if bundle.testzip() or len(set(bundle.namelist())) != len(bundle.namelist()):
            raise ValueError("Archive verification failed")
        for file, expected in {**configuration["sources"], **configuration["reference_sources"]}.items():
            digest = hashlib.sha256(bundle.read(f"ClimX-v5/{file}")).hexdigest()
            if digest != expected:
                raise ValueError(f"The archived {file} differs from the forecast source")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--reference", required=True, type=Path)
    cli.add_argument("--delivery", required=True, type=Path)
    cli.add_argument("--comparison", required=True, type=Path)
    cli.add_argument("--replay", required=True, type=Path)
    args = cli.parse_args()
    build = read(args.source / "run.json")
    model = build["configuration"]
    comparison = read(args.comparison)
    options = tuple(model["comparison"]["v5"])
    if comparison["selected"] != "+".join(options):
        raise ValueError("The forecast uses different weather calibration from the paired validation")
    replay = read(args.replay)
    if replay["indices"] != len(CLIMX_INDEX_COLUMNS) or replay["maximum_absolute_error"] > 1e-5:
        raise ValueError("The independent weather replay is incomplete")
    args.delivery.mkdir(parents=True, exist_ok=True)
    parquet = args.delivery / BASENAME
    shutil.copy2(args.source / BASENAME, parquet)
    checks = verify_parquet(parquet)
    if checks["sha256"] != build["file"]["sha256"]:
        raise ValueError("The delivery differs from the verified forecast")
    previous = args.reference / "submission_climx_native_v4.parquet"
    proposal = Comparison("v5", options)
    exact = {name for group in proposal.anchored_rain_indices.values() for name in group}
    modified = tuple(name for name in proposal.columns if name not in exact)
    checks.update(
        verified_coordinates=coordinates(parquet, args.source, {**model, "strategies": ["v5"]}),
        changed_rows=compare_parquets(parquet, previous, modified),
        model=model, replay=replay, elapsed_seconds=build["elapsed_seconds"],
    )
    verification = args.delivery / "V5-file-verification.json"
    markdown = args.delivery / "ClimX-V5-검증.md"
    write_json(verification, checks)
    markdown.write_text(report(comparison, checks))
    evidence = [(args.comparison, "paired-validation.json"), (args.replay, "independent-replay.json"),
                (verification, verification.name), (markdown, markdown.name),
                (args.source / "configuration.json", "v5-configuration.json"),
                (WORK / "improvement-v3/source-verification.json", "native-training-checksums.json"),
                (WORK / "improvement-v5/v4-error-attribution.json", "v4-error-attribution.json"),
                (WORK / "improvement-v5/native-region-diagnostic.json", "native-region-diagnostic.json"),
                (WORK / "improvement-v5/holdout-replay-equivalence.json", "holdout-replay-equivalence.json"),
                (WORK / "improvement-v5/native-partition-check.json", "index-partition-equivalence.json"),
                (WORK / "improvement-v5/selected-archive-smoke-verification.json", "archive-smoke-verification.json")]
    pack(args.delivery / "ClimX-V5-reproduction.zip", args.reference, model, evidence)
    print(f"Verified {checks['rows']:,} rows and {checks['verified_coordinates']} sampled coordinates")
    print(checks["sha256"], flush=True)


if __name__ == "__main__":
    main()
