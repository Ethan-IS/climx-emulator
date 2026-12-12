"""Verify the complete native V9 Kaggle artifact and its reproduction bundle."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import xarray as xr

from reference_v9 import WORK, v7_reference
from compare_v9 import CASES, read_run
from run_v8 import CLIMX_INDEX_COLUMNS, FIXED, RAIN, files_to_dataset, read, write_indices, write_json
from run_v7 import LAT, LON, TEST_SCENARIO, verify_parquet, write_kaggle_submission_parquet
from run_v9 import BASE
from rain_margins import MARGINAL_MODES, MODE as MARGINAL_MODE, SUPPORTED
from package_v8 import verify_audit_rows
from package_v5 import compare_parquets


BASENAME = "submission_climx_native_v9.parquet"
METHODS = {
    "aerosol-kernel": "비슷한 지역 에어로졸 조건에 가중",
    "aerosol-regression": "지역 에어로졸 회귀",
    MARGINAL_MODE: "에어로졸 조건에 맞춘 계절별 강수 분포",
    SUPPORTED: "학습한 온난화 범위에 따라 보정 강도를 조절한 계절별 강수 분포",
}
SCENARIOS = {"ssp126": "SSP1-2.6", "ssp370": "SSP3-7.0"}
INDICES = ("CDD", "CWD", "Rx5day", "R95p", "R10mm", "SDII")
EXTRA_SOURCES = (
    "improvement-v9/audit_v9.py", "improvement-v9/compare_v9.py", "improvement-v9/package_v9.py",
    "improvement-v9/rain_margins.py", "improvement-v9/experiment-sources/rain_margins.py",
)


def combine_tile(v8: Path, v9: Path, row: int, method: str) -> xr.Dataset:
    stem = f"tile-{row:03d}"
    with xr.open_dataset(v8 / f"{stem}-v8.nc") as previous, xr.open_dataset(v9 / f"{stem}-{method}.nc") as rain:
        if set(rain.data_vars) != set(RAIN):
            raise ValueError("Expected only daily-rain-derived indices from V9")
        weather = xr.merge([previous.drop_vars(list(RAIN)), rain], join="exact")[list(CLIMX_INDEX_COLUMNS)]
        return weather.load()


def assemble(args, validation: dict) -> dict:
    method = validation["selected"]
    configuration = read_run(args.rain)
    reference = read((args.reference or v7_reference(TEST_SCENARIO)) / "configuration.json")
    if (any(configuration[key] != reference[key] for key in (*FIXED, "tile_rows", "index_years"))
            or configuration["target"] != TEST_SCENARIO or configuration["aerosol_methods"] != [method]):
        raise ValueError("V9 production does not share the original native V8 projection settings")
    rows = configuration["tile_rows"]
    if rows != list(range(0, len(LAT), configuration["tile_size"])):
        raise ValueError("Missing native latitude tiles")
    v8_check = read(args.v8_parquet.parent / "V8-file-verification.json")
    with args.v8_parquet.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != v8_check["sha256"]:
            raise ValueError("The V8 reference Parquet changed")
    replay = read(args.audit / "audit.json")
    if (replay["selected"] != method or replay["indices"] != len(CLIMX_INDEX_COLUMNS)
            or any(replay["configuration"][key] != configuration[key] for key in FIXED)):
        raise ValueError("The joint daily forecast used different model settings")
    path = f"tile-{replay['row']:03d}-v9.nc"
    scratch = args.tile_cache or args.out / "assembled-tiles"
    scratch.mkdir(parents=True, exist_ok=True)
    for row in rows:
        write_indices(combine_tile(args.v8_tiles, args.rain, row, method), scratch / f"tile-{row:03d}-v9.nc")
    forecast = files_to_dataset(scratch, "v9", len(rows))
    if dict(forecast.sizes) != {"time": 86, "lat": len(LAT), "lon": len(LON)}:
        raise ValueError("The V9 projection is incomplete")
    np.testing.assert_allclose(forecast.lat, LAT, atol=1e-5, rtol=0.)
    np.testing.assert_allclose(forecast.lon, LON, atol=1e-5, rtol=0.)
    pending = args.out / (BASENAME + ".pending.parquet")
    write_kaggle_submission_parquet(forecast, pending, compression="zstd")
    verified = verify_parquet(pending)
    changed = compare_parquets(pending, args.v8_parquet, RAIN)
    with xr.open_dataset(args.audit / path) as daily, xr.open_dataset(scratch / path) as combined:
        xr.testing.assert_equal(combined, daily)
        checked_rows = verify_audit_rows(pending, daily, replay["row"])
    verified.update(filename=BASENAME, members=configuration["members"], changed_rows=changed, selected=method,
                    sources=configuration["v9_sources"], v8_sha256=v8_check["sha256"],
                    joint_daily_replay={**{key: replay[key] for key in ("grid_locations", "years", "indices")},
                                        "parquet_rows": checked_rows, "max_abs_error": 0.})
    write_json(args.out / "V9-file-verification.json", verified)
    pending.replace(args.out / BASENAME)
    return verified


def report(validation: dict, receipt: dict) -> str:
    mode = validation["selected"]
    average = validation["averages"]
    summaries = {SCENARIOS[case]: validation["primary_folds"][case]["scores"] for case in CASES}
    summaries["두 시나리오 평균"] = average
    separate = validation["ssp585"]["scores"]
    lines = [
        "# ClimX V9 검증", "",
        f"V9은 **{METHODS[mode]}** 방식을 적용해 일별 강수의 발생 빈도와 습윤일 강도를 보정했다. "
        "대회가 제공한 원해상도 검댕·황산염 배출량을 권역과 계절별로 사용했고, "
        "공식 코드로 일별 예측의 지표를 계산했다. [ClimX 공식 규정](https://ipl-uv.github.io/ClimX/#faq)", "",
        "## V8과 동일 조건에서 비교", "",
        f"육지 격자 {validation['land_cells']:,}곳, 기후 권역 {validation['ar6_regions']}곳, "
        f"시나리오당 앙상블 멤버 {validation['members']}개를 사용했다.", "",
        "| 보류 시나리오 | V8 강수 평균 | V9 강수 평균 | 변화 | V8 전체 | V9 전체 | 변화 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, models in summaries.items():
        a, b = models[BASE], models[mode]
        lines.append(f"| {label} | {a['precipitation']:.6f} | {b['precipitation']:.6f} | "
                     f"{b['precipitation']-a['precipitation']:+.6f} | {a['nNSE']:.6f} | "
                     f"{b['nNSE']:.6f} | {b['nNSE']-a['nNSE']:+.6f} |")
    a, b = separate[BASE], separate[mode]
    lines += [
        "", "## SSP5-8.5 완전 보류 검증", "",
        "V8과 V9을 모두 SSP1-2.6·SSP3-7.0 및 공식 과거 자료로 학습했다. "
        "SSP5-8.5의 일별 날씨는 정답 계산에 사용했고, 해당 시나리오의 에어로졸 배출량은 추론 입력으로 사용했다. "
        "두 기존 보류 시나리오로 V9 방식을 확정한 뒤 SSP5-8.5 점수를 계산했다.", "",
        "| 범위 | V8 nNSE | V9 nNSE | 변화 |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (("precipitation", "강수 6개 평균"), ("nNSE", "전체 15개 평균")):
        lines.append(f"| {label} | {a[key]:.6f} | {b[key]:.6f} | {b[key]-a[key]:+.6f} |")
    lines += ["", "## 강수 지표별 nNSE", "",
              "| 지표 | 두 시나리오 V8 | 두 시나리오 V9 | 변화 | SSP5-8.5 V8 | SSP5-8.5 V9 | 변화 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name in INDICES:
        a, b = average[BASE][name], average[mode][name]
        c, d = separate[BASE][name], separate[mode][name]
        lines.append(f"| {name} | {a:.6f} | {b:.6f} | {b-a:+.6f} | {c:.6f} | {d:.6f} | {d-c:+.6f} |")
    audit = receipt["joint_daily_replay"]
    lines += ["", "## 원해상도 파일 검증", "",
              f"- 192×288 격자, 86년, 앙상블 멤버 {receipt['members']}개. "
              f"총 {receipt['rows']:,}행의 ID와 지표 15개를 검사했다.",
              f"- 격자 {audit['grid_locations']}곳의 일별 날씨에서 지표 15개를 재계산해 "
              f"Parquet의 {audit['parquet_rows']:,}행과 대조했다. 값이 모두 일치했다.",
              f"- SHA-256 `{receipt['sha256']}`", "",
              "V9의 Kaggle 공식 점수는 미측정이다.", ""]
    return "\n".join(lines)


def archive(args, receipt: dict, notes: Path) -> None:
    root = Path("ClimX-v9")
    base = Path("ClimX-v8")
    destination = args.out / "ClimX-V9-reproduction.zip"
    comparison = "evidence/V9-paired-validation.json"
    mode = receipt["selected"]
    controls = "VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 "
    with ZipFile(args.base_archive) as prior, ZipFile(destination, "w", ZIP_DEFLATED) as bundle:
        intro = prior.read(str(base / "README.md")).decode()
        commands = intro.split("```sh\n", 1)[1].split("```", 1)[0].splitlines()
        rain_script = (f"rain_margins.py ssp245 --method {mode}" if mode in MARGINAL_MODES
                       else f"run_v9.py ssp245 --variants {mode}")
        steps = [
            ".venv/bin/python improvement-v9/prepare_aerosols.py",
            controls + f".venv/bin/python improvement-v9/{rain_script} --reference run/native-v7 --out run/v9-rain",
            controls + f".venv/bin/python improvement-v9/audit_v9.py --reference run/native-v7 --selection {comparison} --out run/v9-audit",
            ".venv/bin/python improvement-v9/package_v9.py --reference run/native-v7 --v8-tiles run/v8/assembled-tiles "
            "--v8-parquet run/v8/submission_climx_native_v8.parquet --rain run/v9-rain "
            f"--comparison {comparison} --audit run/v9-audit --out run/v9",
        ]
        for name in prior.namelist():
            relative = Path(name).relative_to(base)
            if relative != Path("README.md"):
                bundle.writestr(str(root / relative), prior.read(name))
        for source in dict.fromkeys((*receipt["sources"], *EXTRA_SOURCES)):
            bundle.write(WORK / source, root / source)
        bundle.writestr(str(root / "README.md"), "\n".join([
            "# ClimX V9 native daily forecasting", "",
            "The commands recreate V8 and the V9 daily precipitation emulator using the organizer data. "
            "The V9 step uses the organizer's native target aerosol forcings and the same V8 temperature trajectories.", "",
            "```sh", *commands, *steps, "```", "",
        ]))
        bundle.write(notes, root / "evidence" / notes.name)
        bundle.write(args.comparison, root / comparison)
        bundle.write(args.out / "V9-file-verification.json", root / "evidence/V9-file-verification.json")
    with ZipFile(destination) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)) or bundle.testzip() is not None:
            raise ValueError("Invalid reproduction archive")
        for source, expected in receipt["sources"].items():
            if hashlib.sha256(bundle.read(str(root / source))).hexdigest() != expected:
                raise ValueError(f"Archived source differs from the V9 production source: {source}")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--v8-tiles", type=Path, required=True)
    cli.add_argument("--v8-parquet", type=Path, required=True)
    cli.add_argument("--rain", type=Path, required=True)
    cli.add_argument("--comparison", type=Path, required=True)
    cli.add_argument("--audit", type=Path, required=True)
    cli.add_argument("--tile-cache", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--base-archive", type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    validation = read(args.comparison)
    receipt = assemble(args, validation)
    notes = args.out / "ClimX-V9-검증.md"
    notes.write_text(report(validation, receipt))
    if args.base_archive:
        archive(args, receipt, notes)
    print(f"Verified {receipt['rows']:,} rows for {BASENAME}, SHA-256 {receipt['sha256']}", flush=True)


if __name__ == "__main__":
    main()
