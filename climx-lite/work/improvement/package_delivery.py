"""Copy the verified ClimX submission and package its reproducibility materials."""
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow.parquet as pq
import xarray as xr

from climx_analog import CLIMX_INDEX_COLUMNS, rnNSE, skill_summary, write_json
from verify_parquet import check

WORK = Path(__file__).resolve().parents[1]
IMPROVEMENT = WORK / "improvement"
FINAL = IMPROVEMENT / "native-final"
VALIDATION = IMPROVEMENT / "native-validation"
REPRO = IMPROVEMENT / "reproduction"
DELIVERY = WORK.parents[1] / "outputs/ClimX-Submission"
NAME = "submission_climx_native_analog.parquet"

def clock_spent() -> float:
    first_log = (IMPROVEMENT / "native-final-first-pass.log").read_text()
    last_log = (IMPROVEMENT / "native-final.log").read_text()
    first_output = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+) ssp245 .+elapsed ([0-9.]+)s", first_log)
    completed = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+) Complete in", last_log)
    if first_output is None or completed is None:
        raise ValueError("The native-run timer could not be reconstructed")
    pattern = "%Y-%m-%d %H:%M:%S,%f"
    start_marker = datetime.strptime(first_output[1], pattern)
    end_marker = datetime.strptime(completed[1], pattern)
    return (end_marker - start_marker).total_seconds() + float(first_output[2])

def check_spatial_order(path: Path) -> int:
    points = ((0, 0, 0), (0, 0, 287), (0, 191, 0), (0, 191, 287),
              (28, 36, 120), (41, 82, 250), (48, 109, 131), (67, 135, 22),
              (85, 0, 0), (85, 0, 287), (85, 191, 0), (85, 191, 287))
    coordinates = {(t * 192 + lat) * 288 + lon: (t, lat, lon) for t, lat, lon in points}
    observed = {}
    first_row = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=131_072):
        stop = first_row + batch.num_rows
        for row in coordinates:
            if first_row <= row < stop:
                observed[row] = [batch.column(i)[row-first_row].as_py() for i in range(1, batch.num_columns)]
        first_row = stop
    for row, (year, lat, lon) in coordinates.items():
        tile_start = (lat // 4) * 4
        with xr.open_dataset(FINAL / f"native-{tile_start:03d}.nc") as tile:
            values = tile.isel(time=year, lat=lat-tile_start, lon=lon)
            expected = [float(values[name].item()) for name in CLIMX_INDEX_COLUMNS]
        np.testing.assert_allclose(observed[row], expected, rtol=1e-9, atol=1e-9)
    return len(points)

def duration(seconds: float) -> str:
    minutes, remaining = divmod(round(seconds), 60)
    return f"{minutes}분 {remaining}초"

def main() -> None:
    DELIVERY.mkdir(parents=True, exist_ok=True)
    delivered = DELIVERY / NAME
    shutil.copy2(FINAL / NAME, delivered)
    stats = check(delivered)
    stats["independent_coordinate_checks"] = check_spatial_order(delivered)
    stats["native_wall_seconds"] = clock_spent()
    stats["dataset_revision"] = "262ab0501be8808e909e768e489926356f6639e8"
    stats["upstream_commit"] = "142de0941414cf4b113dd44d2187b46aa53b5ae2"
    write_json(FINAL / "delivered_verification.json", stats)

    native = json.loads((VALIDATION / "ssp370_run.json").read_text())
    lite = json.loads((IMPROVEMENT / "lite-validation-16/verified_validation.json").read_text())
    stages = json.loads((FINAL / "ssp245_run.json").read_text())
    downloads = json.loads((WORK / "data/native/download-run.json").read_text())
    native_summary = skill_summary(native["native"])
    lite_summary = skill_summary(native["upsampled_lite"])
    files = sum(item["bytes"] for item in downloads["files"])
    relative_days = 100 * stats["r10mm_nonzero_rows"] / stats["rows"]
    region_mask, _ = rnNSE._decode_mask()
    locations = np.ix_(native["configuration"]["latitude"], native["configuration"]["longitude"])
    land_sample_count = int(np.count_nonzero(region_mask[locations] >= 0))
    model_card = f"""# ClimX 메인 트랙 제출 검증

## 제출 파일

`{NAME}`은 SSP2-4.5의 2015–2100년 극한기후 지표 예측을 담고 있다. 연도, 위도, 경도 순의 **4,755,456행**과 지표 15개를 검증했다. 12개 좌표에서 행을 독립적으로 찾아 해당 격자의 지표 값과 일치하는지도 확인했다.

10mm 이상 강수일 수 `R10mm`는 {stats["r10mm_nonzero_rows"]:,}행에서 양수이고 전체의 {relative_days:.1f}%에 해당한다. 최대 일일 예측 강수량은 {stages["peak_mm_per_day"]:.1f}mm다.

- 파일 크기 {stats["bytes"]:,}바이트
- SHA-256 `{stats["sha256"]}`

## 모델

공식 ClimX 경량 시나리오에서 온실가스와 전 지구 평균 지표 기온의 관계, 계절별·지역별 변화를 학습했다. 그 변화를 원해상도 과거 날씨 패턴에 적용해 일별 변수 7개를 생성하고, 공식 코드를 통해 각 실현의 극한지표를 계산했다. 제출값은 같은 모델로 만든 12개 실현의 단순 평균이다.

원해상도 입력은 과거 패턴과 극한 기준 계산에 쓰는 과거 파일, 보류 검증에 쓰는 SSP3-7.0 파일이다. 다운로드와 체크섬 검증을 마친 두 파일의 합은 {files / 1e9:.2f}GB다. [공식 데이터](https://huggingface.co/datasets/isp-uv-es/ClimX/tree/262ab0501be8808e909e768e489926356f6639e8)

## 보류 검증

원해상도 SSP3-7.0 검증 시에는 SSP1-2.6과 SSP5-8.5를 학습에 사용했다. 같은 원해상도 정답과 비교한 표본에는 AR6 육상 권역 46개의 격자 {land_sample_count:,}개가 포함된다. nNSE는 주최 측 코드로 계산했다. [공식 평가 방식](https://github.com/IPL-UV/ClimX/blob/142de0941414cf4b113dd44d2187b46aa53b5ae2/rnNSE.py)

| 모델 | 전체 nNSE | 기온 지표 평균 | 강수 지표 평균 |
|---|---:|---:|---:|
| 경량 예측을 확대 | {lite_summary['nNSE']:+.3f} | {lite_summary['temperature']:+.3f} | {lite_summary['precipitation']:+.3f} |
| 원해상도 후보 | **{native_summary['nNSE']:+.3f}** | {native_summary['temperature']:+.3f} | {native_summary['precipitation']:+.3f} |

| 경량 보류 시나리오 | 과거 일별 기후평균 nNSE | 개선 모델 nNSE |
|---|---:|---:|
| SSP1-2.6 | {lite['ssp126']['physical_climatology']['nNSE']:+.3f} | {lite['ssp126']['analog']['nNSE']:+.3f} |
| SSP3-7.0 | {lite['ssp370']['physical_climatology']['nNSE']:+.3f} | {lite['ssp370']['analog']['nNSE']:+.3f} |
| SSP5-8.5 | {lite['ssp585']['physical_climatology']['nNSE']:+.3f} | {lite['ssp585']['analog']['nNSE']:+.3f} |

위 점수는 공개 데이터 기반의 로컬 검증 결과다. 최종 SSP2-4.5 점수는 Kaggle 평가에서 확인할 수 있다. 강수 지표의 평균 nNSE가 여전히 0 아래이며, 경량 데이터에서 학습한 지역별 변화가 원해상도 변화의 세부 차이를 제한한다. [Kaggle 메인 트랙](https://www.kaggle.com/competitions/climx-main-track)

## 실행과 재현

M4 Pro에서 원해상도 구간 계산 시작부터 최종 파일 저장까지 {duration(stats['native_wall_seconds'])}가 걸렸다. 공개 데이터 준비는 별도로 진행했다. 계산 도중 연도 묶음을 적용하고 이미 완료한 12개 구간을 재사용했다. 원해상도 한 구간을 기존 방식과 연도 묶음으로 각각 계산해 15개 지표의 값이 모두 일치함을 확인했다.

재현 ZIP에는 계산 코드, 고정한 환경 버전, 학습 파라미터, 검증 수치, 실행 명령이 들어 있다. [공식 스타터](https://github.com/IPL-UV/ClimX/tree/142de0941414cf4b113dd44d2187b46aa53b5ae2)
"""
    (DELIVERY / "ClimX-제출-검증.md").write_text(model_card)

    evidence = REPRO / "evidence"
    evidence.mkdir(exist_ok=True)
    for source, filename in (
        (FINAL / "ssp245_parameters.npz", "ssp245_parameters.npz"),
        (FINAL / "ssp245_run.json", "native_run.json"),
        (VALIDATION / "ssp370_run.json", "heldout_native_scores.json"),
        (IMPROVEMENT / "lite-validation-16/verified_validation.json", "heldout_lite_scores.json"),
        (IMPROVEMENT / "lite-validation-16/precipitation_ablation.json", "precipitation_ablation.json"),
        (IMPROVEMENT / "native-equivalence.log", "native_index_equivalence.txt"),
        (FINAL / "delivered_verification.json", "file_verification.json"),
    ):
        shutil.copy2(source, evidence / filename)
    shutil.copy2(DELIVERY / "ClimX-제출-검증.md", REPRO / "Model-card.ko.md")
    bundled = DELIVERY / "ClimX-reproduction.zip"
    with ZipFile(bundled, "w", ZIP_DEFLATED) as archive:
        for file in sorted(REPRO.rglob("*")):
            if file.is_file() and "__pycache__" not in file.parts:
                archive.write(file, Path("ClimX-reproduction") / file.relative_to(REPRO))
    with ZipFile(bundled) as archive:
        bad_entry = archive.testzip()
        if bad_entry:
            raise IOError(f"Corrupt archive member: {bad_entry}")
        assert "ClimX-reproduction/scripts/annual_partitions.py" in archive.namelist()
    print(f"Delivered {stats['rows']:,} rows, {stats['bytes']:,} bytes; R10mm > 0 in {relative_days:.2f}% of rows")
    print(f"Native validation {native_summary}; native wall time {duration(stats['native_wall_seconds'])}")
    print(f"Archive validated: {bundled.stat().st_size:,} bytes")
    print(f"SHA-256 {stats['sha256']}")

if __name__ == "__main__":
    main()
