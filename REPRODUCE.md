# 실행과 검증

[ClimX Emulator](README.ko.md) · [English](REPRODUCE.en.md)

각 절은 저장소 루트에서 시작한다. 실험 사본은 Git에서 제외되는 `runs/` 아래에 만든다. [준비 도구](tools/prepare_run.py)는 기존 실행 폴더를 덮어쓰지 않는다.

| 목적 | 필요한 자료 | 확인하는 내용 |
|---|---|---|
| 기록 검증 | Python 3.11 이상 | 소스와 설정 해시, 학습 시나리오 분리, 표본 배정, 지표별 평균 |
| 경량판 실행 | 공식 스타터와 lite NetCDF 7개 | 노트북 학습, 원해상도 형식으로 내보내기, 파일 검사 |
| V19 재조립 | 저장된 연간 지표 타일, 보류 정답, V18 비교 자료 | 보류 점수 재계산, 제출 파일 생성과 전체 행 비교 |
| V19 일별 재계산 | 이전 버전에서 만든 원해상도 입력과 학습 캐시 | 64개와 96개 실현값의 보류 검증, 96개 실현값의 원해상도 예측 |

경량판은 새 환경에서 시작할 수 있다. V19 실행에는 기존 실험 캐시가 필요하다. 원본 NetCDF에서 모든 중간 결과를 한 번에 구축하는 절차는 이 저장소에서 검증하지 않았다.

## 1. 기록과 파일 확인

```sh
python3 tools/verify.py
```

정상이라면 2015–2100년 평균 0.14898849와 2015–2099년 평균 0.10206737을 출력한다. 이 검사는 저장된 보류 점수를 집계한다. 공식 채점 코드로 원본 지표를 다시 평가하려면 4절을 실행한다.

기존 실험 루트에 `climx-lite/work/`와 `outputs/`가 있어야 한다. 경로는 이 장비에서만 사용하는 Git 로컬 설정에 저장할 수 있다. 다른 장비에서는 경로를 직접 지정한다.

```sh
# 기존 실험이 있는 장비에서 한 번만 설정
git config --local climx.cacheRoot /absolute/path/to/experiment
```

```sh
CACHE="$(git config --local --get climx.cacheRoot)"
python3 tools/verify.py --upstream "$CACHE/climx-lite/work/upstream" --outputs "$CACHE/outputs"
```

`--outputs`는 경량판과 V1–V19의 Parquet 20개를 스트리밍 방식으로 해시한다. `--upstream`은 제출 과정에서 불러온 공식 파일 6개를 확인한다. V19 파일만 있다면 `python3 tools/verify.py --submission path/to/submission_climx_native_v19.parquet`을 실행한다.

## 2. Python 환경

실험에는 Python 3.11.14를 사용했다. Git과 curl이 있는 macOS 또는 Linux 셸을 기준으로 작성했다. [실행 환경 목록](climx-lite/work/environment-resolved.txt)은 당시 설치 버전이다. 아래 설치 명령은 [주요 의존성 목록](climx-lite/work/requirements-lite.txt)을 사용한다.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r climx-lite/work/requirements-lite.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
```

공식 스타터는 [IPL-UV/ClimX의 142de094](https://github.com/IPL-UV/ClimX/tree/142de0941414cf4b113dd44d2187b46aa53b5ae2)에 고정했다. 준비 도구는 실험 루트에 해당 저장소가 있으면 로컬 Git 객체를 사용한다. 그 외에는 GitHub에서 내려받는다. 데이터는 [isp-uv-es/ClimX의 262ab050](https://huggingface.co/datasets/isp-uv-es/ClimX/tree/262ab0501be8808e909e768e489926356f6639e8)에 고정했다.

## 3. 공식 경량판

```sh
python tools/prepare_run.py runs/lite --mode lite
(
  set -e
  cd runs/lite/climx-lite/work
  python download_lite.py
  python run_notebook.py
  python verify_submission.py
)
```

[다운로드 기록](outputs/ClimX-lite/download-timing.json)의 입력은 707,644,019바이트다. [노트북 실행 기록](outputs/ClimX-lite/notebook-timing.json)에서 5에포크 학습과 내보내기 등을 포함한 경과 시간은 약 23분이었다. `runs/lite/outputs/ClimX-lite/`에 실행한 노트북과 Parquet이 저장된다. 새로 학습한 신경망은 환경에 따라 예측이 달라질 수 있다.

기존 [경량판 결과](outputs/ClimX-lite/verification.json)는 10mm 이상 강수일 수(`R10mm`)가 전 행에서 0이었다. 경량판은 실행과 파일 형식을 확인하는 기준으로 사용했다. [원해상도 V19](outputs/ClimX-V19/V19-file-verification.json)에서는 4,540,685행에서 이 지표가 양수였다.

## 4. 저장된 타일로 V19 재채점 및 재조립

```sh
CACHE="$(git config --local --get climx.cacheRoot)"
python tools/prepare_run.py runs/replay --mode replay --cache-root "$CACHE"
(
  set -e
  cd runs/replay/climx-lite/work
  python improvement-v19/package_v19.py compare
  python improvement-v19/package_v19.py assemble
)
python tools/verify.py --upstream runs/replay/climx-lite/work/upstream --submission runs/replay/outputs/ClimX-V19/submission_climx_native_v19.parquet
```

- `compare`는 SSP1-2.6과 SSP3-7.0의 V4 정답 타일, SSP5-8.5의 V9 정답 타일과 V19 보류 예측을 대조한다. V18의 두 소규모 실험과도 비교한다.
- `assemble`은 기존 V18 Parquet과 64개 실현값의 재계산 결과를 비교한다. 96개 실현값에서는 위도 인덱스 130에서 시작하는 타일을 연도 묶음 85년과 11년으로 각각 계산한 결과가 같은지 확인한다.
- 전체 격자 4,755,456행의 ID와 15개 지표를 검사하고 49,536행을 독립 타일과 대조한다. 제출본 크기는 158,962,141바이트이며 [검증 기록](outputs/ClimX-V19/V19-file-verification.json)에 SHA-256이 있다.

## 5. 기존 학습 입력으로 V19 일별 예측 다시 계산

`native` 모드에서는 이전 V19 예측 타일을 가져오지 않는다. 원해상도 학습 입력 수백 GB를 기존 경로에서 참조한다. 4절과 별도로 실행할 수 있다. 메모리가 부족하면 `--workers`를 줄인다.

```sh
CACHE="$(git config --local --get climx.cacheRoot)"
python tools/prepare_run.py runs/native --mode native --cache-root "$CACHE"
(
  set -e
  cd runs/native/climx-lite/work
  python improvement-v19/run_v19.py validate --counts 64 96 --out improvement-v19/paired --workers 7
  python improvement-v19/run_v19.py ssp245 --counts 96 --out improvement-v19/native --workers 3
  python improvement-v19/run_v19.py ssp245 --counts 64 --out improvement-v19/replay --rows 130 --workers 1
  python improvement-v19/run_v19.py ssp245 --counts 96 --out improvement-v19/audit --rows 130 --partition 11 --workers 1
  python improvement-v19/package_v19.py compare
  python improvement-v19/package_v19.py assemble
)
python tools/verify.py --submission runs/native/outputs/ClimX-V19/submission_climx_native_v19.parquet
```

기존 실험에서 보류 검증 48개 타일은 약 1시간 51분, 원해상도 예측 96개 타일은 약 4시간 27분이 걸렸다. 실행 당시 일부 타일을 추가 작업자가 병행했다. 같은 설정으로 재개할 때는 준비 단계를 건너뛰고 해당 `run_v19.py` 명령을 다시 실행한다. 설정과 결과의 해시가 모두 일치하는 타일만 재사용한다.

### 입력의 출처

[준비 도구](tools/prepare_run.py)의 `FEATURES`, `PARAMETERS`, `REFERENCE`에 필요한 상대 경로가 있다. 실험 사본에서는 캐시를 심볼릭 링크로 연결한다. 원본 캐시는 유지하고, 위 실행 경로에서 입력 파일을 직접 수정하지 않는다.

| 구성 | 관련 코드 또는 기록 |
|---|---|
| 과거 극한 기준, 월별 통계, 날씨 연도 | [과거 자료](climx-lite/work/improvement/climx_native.py) · [원해상도 준비](climx-lite/work/improvement-v3/prepare_v3.py) · [위도별 데이터 배치](climx-lite/work/improvement-v3/tile_cache.py) |
| 임계값, 기상 통계, SSP5-8.5 추가 | [V4](climx-lite/work/improvement-v4/prepare_thresholds.py) · [V5](climx-lite/work/improvement-v5/prepare_v5.py) · [V6](climx-lite/work/improvement-v6/prepare_v6.py) |
| 강수 지속, 과거 기온, 에어로졸 | [V7](climx-lite/work/improvement-v7/prepare_v7.py) · [V8](climx-lite/work/improvement-v8/prepare_v8.py) · [V9](climx-lite/work/improvement-v9/prepare_aerosols.py) |
| 초기 상태, 지역 기온, 계절별 강수 | [V10](climx-lite/work/improvement-v10/start_state.py) · [V11](climx-lite/work/improvement-v11/bias-model/weather_statistics.py) · [V12](climx-lite/work/improvement-v12/rain_inputs.py) |
| 기온 분포, 임계값, 계절별 편향 | [V13](climx-lite/work/improvement-v13/weather_quantiles.py) · [V14](climx-lite/work/improvement-v14/threshold_archive.py) · [V15](climx-lite/work/improvement-v15/seasonal_bias_native.py) |
| 온난화 단계, 최저기온, 기온 반응 | [V16](climx-lite/work/improvement-v16/seasonal_transition.py) · [V17](climx-lite/work/improvement-v17/night_distribution.py) · [V18](climx-lite/work/improvement-v18/local_response.py) |
| V19 재현에 쓰는 고정값 | [이전 실험 설정](records/inputs) · [예측 설정과 타일 기록](records/v19) |

과거 실험용 스크립트 중 일부는 해당 버전의 중간 결과나 당시 재현 ZIP의 디렉터리 배치를 전제로 한다. 제출 시점의 모델 소스와 해시를 보존하기 위해 원래 디렉터리 구조를 유지했다.

## 6. 그림 다시 만들기

[시각화 코드](docs/figures/render.py)는 [시나리오별 검증 점수](outputs/ClimX-V19/V19-paired-validation.json)를 읽어 두 기간의 지표별 점수 변화를 그린다. 그래프만 그릴 때는 NumPy와 Matplotlib만 있으면 된다. 2절에서 만든 가상 환경에서도 실행할 수 있다.

```sh
python docs/figures/render.py
```

기존 실험 루트를 1절처럼 설정했다면 아래 명령으로 지도와 [생육기간 집계](docs/figures/calendar.json)도 다시 만들 수 있다. 실행하면 `docs/figures/`의 그림 두 개와 집계 JSON을 덮어쓴다.

```sh
CACHE="$(git config --local --get climx.cacheRoot)"
python docs/figures/render.py --cache-root "$CACHE"
```

지도는 V19 제출 파일의 SHA-256을 확인한 뒤 TXx를 연도·위도·경도 순서로 배치하고 2080~2099년 평균을 섭씨로 환산해 Equal Earth 도법으로 그린다. 생육기간(GSL)은 보류한 각 시나리오에서 2100년 포함 여부에 따라 정답의 분산이 채점 기준을 넘는 격자 수를 집계한다. 같은 격자라도 시나리오가 다르면 별도 건으로 센다.
