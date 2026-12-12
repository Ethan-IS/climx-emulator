"""Assemble and verify the selected V8 native daily model and deliver its artifacts."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow.parquet as pq
import xarray as xr

from run_v8 import BASE, CLIMX_INDEX_COLUMNS, FIXED, HERE, RAIN, THERMAL_COLUMNS, WORK, digest, read, write_indices, write_json
from run_v7 import LAT, LON, files_to_dataset, verify_parquet, write_kaggle_submission_parquet
from package_v3 import coordinates
from package_v5 import compare_parquets


BASENAME = "submission_climx_native_v8.parquet"
SCENARIOS = {"ssp126": "SSP1-2.6", "ssp370": "SSP3-7.0"}
NAMES = {"v7": "V7", "v8": "V8", "historical-pattern": "과거 기온 추가", "historical-cool": "과거 기온 추가 · 낮은 온난화에 가중",
         "circulation": "습도·기압 강수 보정", "circulation-heavy": "습도·기압 폭우 보정"}
COMPONENTS = {"temperature": THERMAL_COLUMNS, "rain": RAIN}


def combine_tile(source: Path, row: int, branches: dict) -> xr.Dataset:
    stem = f"tile-{row:03d}"
    with xr.open_dataset(source / f"{stem}-{BASE}.nc") as previous:
        baseline = previous[list(CLIMX_INDEX_COLUMNS)].load()
    for component, (path, mode) in branches.items():
        with xr.open_dataset(path / f"{stem}-{mode}.nc") as added:
            fields = list(COMPONENTS[component])
            if set(added.data_vars) != set(fields):
                raise ValueError("A V8 component produced an unexpected climate index")
            baseline = xr.merge([baseline.drop_vars(fields), added[fields].load()], join="exact")
    return baseline[list(CLIMX_INDEX_COLUMNS)]


def verify_sources(args, previous: dict, choices: dict) -> tuple[dict, dict]:
    hashes, branches = {}, {}
    for kind, columns in COMPONENTS.items():
        path, mode = getattr(args, kind), choices[kind]
        if mode is None:
            continue
        if path is None:
            raise ValueError(f"Missing selected daily {kind} forecast")
        config = read(path / "run.json")["configuration"]
        if (any(config[name] != previous[name] for name in (*FIXED, "tile_rows"))
                or config["v7_reference_sha256"] != digest(args.reference / "configuration.json")
                or config["component"] != kind or config["candidates"] != [mode]):
            raise ValueError(f"V8 used a different production configuration for {kind}")
        for file, expected in config["v8_sources"].items():
            if digest(WORK / file) != expected:
                raise ValueError(f"Forecast code changed: {file}")
        hashes.update(config["v8_sources"])
        branches[kind] = path, mode
    if not branches:
        raise ValueError("No validated improvement was selected")
    return hashes, branches


def verify_audit_rows(parquet: Path, expected: xr.Dataset, first_latitude: int) -> int:
    years = np.arange(expected.sizes["time"], dtype=np.int64)
    first = first_latitude * len(LON)
    cells = np.arange(first, first + expected.sizes["lat"] * len(LON), dtype=np.int64)
    row_ids = (years[:, None] * len(LAT) * len(LON) + cells).ravel()
    values = {
        name: expected[name].transpose("time", "lat", "lon").values.ravel()
        for name in CLIMX_INDEX_COLUMNS
    }
    matched = 0
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=131_072):
        actual_ids = batch.column("row_id").to_numpy()
        start = np.searchsorted(row_ids, actual_ids[0])
        stop = np.searchsorted(row_ids, actual_ids[-1], side="right")
        if start == stop:
            continue
        positions = row_ids[start:stop] - actual_ids[0]
        np.testing.assert_array_equal(actual_ids[positions], row_ids[start:stop])
        for name, expected_values in values.items():
            np.testing.assert_array_equal(batch.column(name).to_numpy()[positions], expected_values[start:stop])
        matched += stop - start
    if matched != len(row_ids):
        raise ValueError("The final Parquet is missing independently replayed rows")
    return int(matched)


def assemble(args) -> tuple[dict, Path]:
    comparison = read(args.comparison)
    reference = read(args.reference / "configuration.json")
    chosen = {kind: selection["selected"] for kind, selection in comparison["selections"].items()}
    hashes, branches = verify_sources(args, reference, chosen)
    rows = reference["tile_rows"]
    assert rows == list(range(0, len(LAT), reference["tile_size"])) and reference["target"] == "ssp245"
    tile_folder = args.tile_cache or args.out / "assembled-tiles"
    tile_folder.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        write_indices(combine_tile(args.reference, row, branches), tile_folder / f"tile-{row:03d}-v8.nc")
    prediction = files_to_dataset(tile_folder, "v8", len(rows))
    if dict(prediction.sizes) != {"time": 86, "lat": len(LAT), "lon": len(LON)}:
        raise ValueError("The native V8 projection is incomplete")
    np.testing.assert_allclose(prediction.lat, LAT, rtol=0., atol=1e-5)
    np.testing.assert_allclose(prediction.lon, LON, rtol=0., atol=1e-5)
    forecast = args.out / BASENAME
    temporary = forecast.with_suffix(".pending.parquet")
    write_kaggle_submission_parquet(prediction, temporary, compression="zstd")
    verified = verify_parquet(temporary)
    verified["filename"] = forecast.name
    path = args.reference / "submission_climx_native_v7.parquet"
    with path.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != read(args.reference / "run.json")["file"]["sha256"]:
            raise ValueError("The V7 reference Parquet changed")
    changed = tuple(index for kind in branches for index in COMPONENTS[kind])
    verified.update(members=reference["members"], selected=chosen, sources=hashes,
                    verified_coordinates=coordinates(temporary, tile_folder, {**reference, "strategies": ["v8"]}),
                    changed_rows=compare_parquets(temporary, path, changed))
    if args.audit:
        check = read(args.audit / "audit.json")
        if (check["selection"] != chosen or any(check["configuration"][key] != reference[key] for key in FIXED)
                or check["indices"] != 15):
            raise ValueError("The joint daily audit used different forecast settings")
        tile = f"tile-{check['row']:03d}-v8.nc"
        with xr.open_dataset(tile_folder / tile) as saved, xr.open_dataset(args.audit / tile) as computed:
            xr.testing.assert_equal(saved, computed)
            checked_rows = verify_audit_rows(temporary, computed, check["row"])
        verified["joint_daily_replay"] = {key: check[key] for key in ("grid_locations", "years", "indices")}
        verified["joint_daily_replay"]["parquet_rows"] = checked_rows
        verified["joint_daily_replay"]["max_abs_error"] = 0.
    write_json(args.out / "V8-file-verification.json", verified)
    temporary.replace(forecast)
    return verified, forecast


def report(comparison: dict, verified: dict) -> str:
    result = comparison["averages"]
    chosen = verified["selected"]
    lines = [
        "# ClimX V8 검증", "", "## V7과 동일 조건에서 검증", "",
        "SSP1-2.6과 SSP3-7.0을 각각 통째로 보류했다. 원해상도 육지 격자 "
        f"{comparison['matched']['land_cells']:,}개가 속한 기후 권역 {comparison['matched']['ar6_regions']}곳과 "
        f"시나리오당 {comparison['matched']['members']}개 실현을 사용했다. "
        "공식 지표는 일별 예측에서 계산했다.", "",
        "| 후보 | SSP1-2.6 | SSP3-7.0 | 전체 평균 nNSE | V7 대비 |",
        "|---|---:|---:|---:|---:|",
    ]
    for candidate in result:
        a, b = (comparison["folds"][case][candidate]["nNSE"] for case in SCENARIOS)
        mean = result[candidate]["nNSE"]
        lines.append(f"| {NAMES[candidate]} | {a:.6f} | {b:.6f} | {mean:.6f} | {mean-result[BASE]['nNSE']:+.6f} |")
    lines += ["", "## 지표별 V8 결과", "", "| 지표 | V7 | V8 | 변화 |", "|---|---:|---:|---:|"]
    for name in (*CLIMX_INDEX_COLUMNS, "temperature", "precipitation", "nNSE"):
        before, after = result[BASE][name], result["v8"][name]
        label = {"temperature": "기온 9개 평균", "precipitation": "강수 6개 평균", "nNSE": "전체 15개 평균"}.get(name, name)
        lines.append(f"| {label} | {before:.6f} | {after:.6f} | {after-before:+.6f} |")
    methods = " · ".join(NAMES[name] for name in chosen.values() if name)
    lines += [
        "", f"보류 검증 결과로 V8에 **{methods}**를 적용했다.",
        "기온 실험은 대회 제공 원해상도 1965~2014년 지역별 월 기온을 사용했다. "
        "강수 실험은 일별 습도와 해면기압의 계절 편차, 전날 강우 여부에 따라 강우 발생 확률을 보정했다.",
        "", "## 원해상도 파일", "",
        f"- {verified['rows']:,}행의 ID와 공식 지표 15개를 검사했다. "
        f"격자·연도 조합 {verified['verified_coordinates']}곳의 값이 Parquet과 일치했다.",
    ]
    if "joint_daily_replay" in verified:
        audit = verified["joint_daily_replay"]
        lines.append(f"- 격자 {audit['grid_locations']}곳의 일별 날씨에서 {audit['years']}년치 지표를 재계산했다. "
                     f"제출 파일에 들어간 {audit['parquet_rows']:,}행에서 지표 15개가 모두 일치했다.")
    lines.extend([f"- SHA-256 `{verified['sha256']}`", "", "V8의 Kaggle 공식 점수는 미측정이다.",
                  "", "[ClimX 공식 규정](https://ipl-uv.github.io/ClimX/#faq)", ""])
    return "\n".join(lines)


def archive(args, verified: dict, doc: Path) -> None:
    target = args.out / "ClimX-V8-reproduction.zip"
    root = Path("ClimX-v8")
    with ZipFile(args.base_archive) as upstream, ZipFile(target, "w", ZIP_DEFLATED) as bundle:
        steps = upstream.read("ClimX-v7/README.md").decode().split("```sh\n", 1)[1].splitlines()
        steps = steps[:next(i for i, command in enumerate(steps) if "improvement/verify_parquet.py" in command)]
        for name in upstream.namelist():
            relative = Path(name).relative_to("ClimX-v7")
            if relative.name == "README.md" or relative.parts[0] == "evidence":
                continue
            bundle.writestr(str(root / relative), upstream.read(name))
        steps.append(".venv/bin/python improvement-v8/prepare_v8.py")
        uses = []
        for kind, choice in verified["selected"].items():
            if choice:
                directory = f"run/v8-{kind}"
                steps.append(f".venv/bin/python improvement-v8/run_v8.py {kind} ssp245 --reference-v6 reference-v6 "
                             f"--reference-v7 run/native-v7 --variants {choice} --out {directory}")
                uses.extend([f"--{kind}", directory])
        audit_row = read(args.audit / "audit.json")["row"] if args.audit else 74
        steps.append(".venv/bin/python improvement-v8/audit_v8.py --reference reference-v6 --reference-v7 run/native-v7 "
                     f"--comparison evidence/{args.comparison.name} --row {audit_row} --out run/v8-audit")
        steps.append(".venv/bin/python improvement-v8/package_v8.py --reference run/native-v7 "
                     f"--comparison evidence/{args.comparison.name} {' '.join(uses)} --audit run/v8-audit --out run/v8")
        bundle.writestr(str(root / "README.md"), "\n".join([
            "# ClimX V8 native daily emulator", "",
            "This reproduces the native training caches and daily emulator from the organizer data. "
            "The selected corrections use the same daily member assignments as V7. The unchanged official calculations "
            "are reused from the identical daily fields generated in the V7 step.", "", "```sh", *steps, "```", "",
        ]))
        files = set(verified["sources"]) | {
            "improvement-v3/package_v3.py", "improvement-v5/package_v5.py", "improvement-next/thermal_balance.py",
            "improvement-v7/follow-up/temperature_check.py", "improvement-v8/history_temperature.py",
            "improvement-v8/rain_context.py", "improvement-v8/prepare_v8.py", "improvement-v8/compare_v8.py",
            "improvement-v8/audit_v8.py", "improvement-v8/package_v8.py",
        }
        for file in sorted(files):
            bundle.write(WORK / file, root / file)
        for evidence in (doc, args.comparison, args.out / "V8-file-verification.json"):
            bundle.write(evidence, root / "evidence" / evidence.name)
    with ZipFile(target) as package:
        if package.testzip() is not None:
            raise ValueError("The V8 reproduction archive is corrupt")
        for file, expected in verified["sources"].items():
            if hashlib.sha256(package.read(str(root / file))).hexdigest() != expected:
                raise ValueError(f"The archived model differs from the production source: {file}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tile-cache", type=Path)
    parser.add_argument("--temperature", type=Path)
    parser.add_argument("--rain", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--base-archive", type=Path)
    args = parser.parse_args()
    result, prediction = assemble(args)
    doc = args.out / "ClimX-V8-검증.md"
    doc.write_text(report(read(args.comparison), result))
    if args.base_archive:
        archive(args, result, doc)
    print(f"Verified {result['rows']:,} rows for {prediction.name}, SHA-256 {result['sha256']}")


if __name__ == "__main__":
    main()
