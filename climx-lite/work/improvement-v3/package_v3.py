"""Verify UTF-8 reports, Parquet layout, and reproducibility materials for ClimX V3."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow.parquet as pq
import xarray as xr

from prepare_v3 import WORK
from climx_analog import CLIMX_INDEX_COLUMNS, RELEASE, TRAIN_SCENARIOS
from model_v3 import STRATEGIES
from verify_parquet import check as verify_parquet

UPSTREAM = "142de0941414cf4b113dd44d2187b46aa53b5ae2"
BASENAME = "submission_climx_native_v3.parquet"
POINTS = ((0,0,0),(0,0,287),(0,191,0),(0,191,287),(19,51,107),(30,79,217),(42,105,194),
          (54,122,38),(71,156,270),(85,0,0),(85,0,287),(85,191,0),(85,191,287))
SCENARIO_NAMES={"ssp126":"SSP1-2.6","ssp370":"SSP3-7.0","ssp585":"SSP5-8.5"}


def json_file(path: Path) -> dict:
    return json.loads(path.read_text())


def coordinates(parquet: Path, run: Path, config: dict) -> int:
    point_lookup = {(t*192+lat)*288+lon:(t,lat,lon) for t,lat,lon in POINTS}
    recovered = {}
    offset = 0
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=131072):
        end = offset+batch.num_rows
        for row in point_lookup:
            if offset<=row<end:
                recovered[row]=[batch.column(col)[row-offset].as_py() for col in range(1,batch.num_columns)]
        offset=end
    tile_size=config["tile_size"]
    for index,(time,lat,lon) in point_lookup.items():
        first=lat//tile_size*tile_size
        name=config["strategies"][0]
        with xr.open_dataset(run/f"tile-{first:03d}-{name}.nc") as source:
            hit=source.isel(time=time,lat=lat-first,lon=lon)
            expected=[hit[col].item() for col in CLIMX_INDEX_COLUMNS]
            np.testing.assert_array_equal(recovered[index],expected)
    return len(POINTS)


def verify_ensemble(run: Path, strategy: str) -> dict:
    with np.load(run/"emulator_parameters.npz") as parameters:
        choices=parameters[f"{strategy}_indices"]
        cases=parameters[f"{strategy}_scenarios"]
        years=parameters[f"{strategy}_years"]
        members=STRATEGIES[strategy].members
        if choices.shape!=(86,members):
            raise ValueError("Forecast years or ensemble size differ from the run configuration")
        available=len(set(zip(cases,years,strict=True)))
        if available!=len(years) or choices.min()<0 or choices.max()>=available:
            raise ValueError("The analog bank must contain unique training years indexed by scenario")
        if np.any(np.diff(np.sort(choices,axis=1),axis=1)==0):
            raise ValueError("A single realization-year contains repeated donor weather")
        return {"members_per_year":members,
                "annual_pattern_sources":{str(name):int(np.count_nonzero(cases==name)) for name in np.unique(cases)}}


def make_readme(config: dict) -> str:
    name=config["strategies"][0]
    sources=config["train"]
    forcing=config["forcing_only_training"]
    auxiliary=config["ancillary_training"]
    command=[
        "uv venv --python 3.11 .venv",
        "uv pip install --python .venv/bin/python -r requirements.txt",
        ".venv/bin/python download_lite.py",
        ".venv/bin/python improvement/download_native.py --with-validation",
    ]
    command.extend(f".venv/bin/python improvement-v2/fetch_public_native.py {case}"
                   for case in sources if case!="ssp370")
    command.append(f".venv/bin/python improvement-v3/prepare_v3.py native {' '.join(sources)}")
    forcing_flag=f" --extra-forcing {' '.join(forcing)}" if forcing else ""
    ancillary_flag=f" --ancillary-train {' '.join(auxiliary)}" if auxiliary != sources else ""
    command.append(
        "VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 "
        ".venv/bin/python improvement-v3/run_v3.py native ssp245 "
        f"--train {' '.join(sources)}{forcing_flag}{ancillary_flag} --strategies {name} "
        f"--tile {config['tile_size']} --batch {config['batch']} --index-years {config['index_years']} "
        f"--workers 6 --output run/native-v3"
    )
    command.append(f".venv/bin/python improvement/verify_parquet.py run/native-v3/{BASENAME} --out run/verification.json")
    return f"""# ClimX V3 native daily analog emulator

This package uses the public official data at `{RELEASE}` and official index and evaluation code
at `{UPSTREAM}`. The archive includes the inference sources, forcing fit, analog assignments, and
local validation evidence. The fitted regional response fields are recomputed from the official
training data when building each tile.

Run from the extracted directory. Each native NetCDF takes about 33 GB. The processed weather
caches take roughly another 35 GB per native scenario.
For faster repeated native inference, the optional `improvement-v3/tile_cache.py` helper creates
an equivalent additional layout of the analog arrays in latitude order.

```sh
{chr(10).join(command)}
```

The emulator produces seven daily weather variables at each of the 192×288 locations. The
main-track Parquet contains the unweighted mean of the 15 official indices over all selected
realizations. No weather or indices from the SSP2-4.5 evaluation targets were used in training.

This command reproduces the independent native reference comparison. SSP1-2.6 supplies the
reference, while the regional weather model fits SSP3-7.0 and the global temperature fit also
uses the public lightweight SSP5-8.5 path.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \\
  .venv/bin/python improvement-v3/run_v3.py native ssp126 --train ssp370 \\
  --extra-forcing ssp585 --strategies legacy12 legacy24 cohort48 \\
  --tile 6 --batch 2 --index-years 43 --workers 3 --output run/held-out-ssp126
```

[ClimX rules and data](https://ipl-uv.github.io/ClimX/) ·
[Pinned public dataset](https://huggingface.co/datasets/isp-uv-es/ClimX/tree/{RELEASE})
"""


def report(config: dict, record: dict, checks: dict, experiments: dict, audit: dict) -> str:
    name=config["strategies"][0]
    method=STRATEGIES[name]
    native=", ".join(SCENARIO_NAMES[scenario] for scenario in config["train"])
    extra=", ".join(SCENARIO_NAMES[scenario] for scenario in config["forcing_only_training"])
    auxiliary=", ".join(SCENARIO_NAMES[scenario] for scenario in config["ancillary_training"])
    lite=experiments["lite"]
    arm=lite.get(name,{})
    rows=[]
    for scenario in TRAIN_SCENARIOS:
        previous=lite.get("legacy24",{}).get(scenario)
        measured=arm.get(scenario)
        if previous is not None and measured is not None:
            rows.append(f"| {SCENARIO_NAMES[scenario]} | {previous:.5f} | {measured:.5f} | {measured-previous:+.5f} |")
    bridge=experiments.get("native_to_lite",{})
    runs=[]
    for label,item in bridge.items():
        if item.get("previous") is not None:
            runs.append(f"| {label} | {item['previous']:.5f} | {item['score']:.5f} |")
        else:
            runs.append(f"| {label} | 비교군 미실행 | {item['score']:.5f} |")
    for label,item in experiments.get("native",{}).items():
        old = item.get("previous")
        runs.append(f"| {label} | {old:.5f} | {item['score']:.5f} |" if old is not None
                    else f"| {label} | 비교군 미실행 | {item['score']:.5f} |")
    minute,second=divmod(round(record["elapsed_seconds"]),60)
    observed=audit["base"]["nNSE"]
    oracle=audit["with_perfect_mean_diagnostic"]["nNSE"]
    native_names=experiments.get("native_source_sha256",{})
    source_proof=", ".join(f"`{case}` `{digest}`" for case,digest in native_names.items())
    source_sentence=f"원해상도 NetCDF를 주최 측 배포 SHA-256과 대조했다. {source_proof}\n" if source_proof else ""
    discussion=experiments.get("discussion","")
    replay=checks.get("archive_replay")
    replay_result=""
    if replay:
        replay_result=(f"- 재현 ZIP으로 격자 {replay['coordinates']}개를 다시 계산했다. "
                       f"{replay['years']}년의 지표 {replay['indices']}개를 비교한 최대 절대 오차는 "
                       f"{replay['maximum_absolute_error']:g}이었다.\n")
    return f"""# ClimX V3 원해상도 제출 후보

## 모델과 학습 자료

**SSP2-4.5의 일별 날씨를 {method.members}개 실현으로 예측**하고, 공식 극한기후 지표 15개를 계산한 뒤 산술평균했다. 지역별 기온과 강수는 {native} 원해상도 자료에서 학습했다. 습도·해면기압·풍속에는 {auxiliary} 원해상도 자료를 사용했다. 전 지구 온난화 경로를 맞출 때 추가로 활용한 경량 시나리오는 {extra or '없음'}이다. SSP2-4.5는 주최 측이 공개한 외부 강제력만 사용했다. [공식 대회 규칙](https://ipl-uv.github.io/ClimX/)

{source_sentence}
날씨 표본을 뽑는 방식과 개수를 비교하고, 계절별 기온 평균 및 강수량 분포 보정을 일별 예측에 적용해 검증했다. 공개 SSP1-2.6에서 검증 정답으로 평균 편향을 제거했을 때 진단용 nNSE는 {observed:.5f}에서 {oracle:.5f}까지 올랐다. 이 수치는 평균 편향이 차지하는 크기를 확인한 결과다.

## 완전히 가린 경량 시나리오

| 가린 시나리오 | 기존 24개 구성 | 선택한 V3 구성 | 변화 |
|---|---:|---:|---:|
{chr(10).join(rows)}

## 원해상도 예측 또는 원해상도 정답을 사용한 비교

| 검증 | 기존 점수 | 개선 실험 점수 |
|---|---:|---:|
{chr(10).join(runs)}

같은 보류 시나리오의 점수끼리 비교했다. 각 실험에서 사용한 훈련 시나리오, 출력 해상도, 실현 수, 지표별 근거는 재현 ZIP에 기록했다. V3의 Kaggle 공식 점수는 미측정이다.

{discussion}

## 제출 파일 검증

- `{BASENAME}`, {checks['rows']:,}행과 15개 공식 지표
- {checks['bytes']:,}바이트, SHA-256 `{checks['sha256']}`
- 2015~2100년의 각 예측 연도에 서로 다른 학습 시나리오·연도 쌍에서 고른 날씨 표본을 {checks['ensemble']['members_per_year']}개씩 사용했다.
- 전체 행 ID와 유한값을 검사했다. {checks['verified_coordinates']}개 시공간 좌표의 Parquet 값이 원래 계산과 정확히 일치했다.
{replay_result}- 준비된 학습 캐시에서 최종 학습·원해상도 예측·파일 검증까지의 실행 타이머는 {minute}분 {second}초를 기록했다.
"""


def main() -> None:
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("delivery",type=Path)
    cli.add_argument("--experiments",type=Path,required=True)
    cli.add_argument("--archive-verification",type=Path)
    cli.add_argument("--evidence",type=Path,nargs="*",default=[])
    args=cli.parse_args()
    record=json_file(args.run/"run.json")
    config=record["configuration"]
    args.delivery.mkdir(parents=True,exist_ok=True)
    input_path=args.run/BASENAME
    output=args.delivery/BASENAME
    shutil.copy2(input_path,output)
    checks=verify_parquet(output)
    if checks["sha256"]!=record["file"]["sha256"]:
        raise ValueError("The copied Parquet does not match the verified model output")
    checks.update({"verified_coordinates":coordinates(output,args.run,config),"model":config,
                   "ensemble":verify_ensemble(args.run,config["strategies"][0]),
                   "elapsed_seconds":record["elapsed_seconds"],"official_index_code":UPSTREAM})
    evidence=list(args.evidence)
    if args.archive_verification:
        checks["archive_replay"]=json_file(args.archive_verification)
        evidence.append(args.archive_verification)
    proof=args.delivery/"V3-file-verification.json"
    proof.write_text(json.dumps(checks,indent=2)+"\n")
    audit=json_file(WORK/"improvement-v3/weak_pathway.json")
    report_file=args.delivery/"ClimX-V3-검증.md"
    report_file.write_text(report(config,record,checks,json_file(args.experiments),audit))
    editions={
        "improvement":("annual_partitions.py","climx_analog.py","climx_native.py","download_native.py","verify_parquet.py"),
        "improvement-v2":("bridge_lite_holdout.py","fetch_public_native.py","future_model.py","future_runner.py","native_inputs.py"),
        "improvement-v3":("aerosol_diagnostic.py","bridge_v3.py","model_v3.py","prepare_v3.py",
                          "remaining_errors.py","run_v3.py","tile_cache.py","verify_sources_v3.py"),
    }
    archive=args.delivery/"ClimX-V3-reproduction.zip"
    vendored=WORK/"improvement/reproduction/upstream"
    deps=(WORK/"improvement/reproduction/requirements.txt").read_text()
    with ZipFile(archive,"w",ZIP_DEFLATED) as package:
        package.writestr("ClimX-v3/README.md",make_readme(config))
        package.writestr("ClimX-v3/requirements.txt",deps.rstrip()+"\nh5netcdf==1.3.0\n")
        lite=(WORK/"download_lite.py").read_text().replace('revision = curl_json(api)["sha"]',f'revision = "{RELEASE}"')
        package.writestr("ClimX-v3/download_lite.py",lite)
        for folder, names in editions.items():
            for name in names:
                package.write(WORK/folder/name,f"ClimX-v3/{folder}/{name}")
        for source in sorted(vendored.rglob("*")):
            if source.is_file() and "__pycache__" not in source.parts:
                package.write(source,Path("ClimX-v3/upstream")/source.relative_to(vendored))
        for path in (args.run/"emulator_parameters.npz",args.run/"run.json",args.experiments,proof,report_file,*evidence):
            package.write(path,f"ClimX-v3/evidence/{path.parent.name}-{path.name}")
    with ZipFile(archive) as package:
        if package.testzip() or len(package.namelist())!=len(set(package.namelist())):
            raise OSError("Failed to verify the reproducibility archive")
    print(f"Verified {checks['rows']:,} rows, {checks['verified_coordinates']} coordinate checks, {checks['bytes']:,} bytes")
    print(checks["sha256"])


if __name__=="__main__":
    main()
