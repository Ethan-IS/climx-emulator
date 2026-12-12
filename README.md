# ClimX Emulator

Native-resolution daily weather emulation for the [ClimX main track](https://www.kaggle.com/competitions/climx-main-track). This repository covers the official lite baseline and 19 iterations of a weather analog ensemble.

**V19의 Kaggle 공개 점수는 0.10346**이다. SSP2-4.5의 2015–2100년 일별 날씨를 192 × 288 격자에서 예측하고, 실현값 96개에서 극한기후 지표 15개를 계산했다.

[실행 방법](REPRODUCE.md) · [V19 검증 보고서](outputs/ClimX-V19/ClimX-V19-검증.md) · [모델 코드](climx-lite/work/improvement-v19/run_v19.py) · [파일 검증 기록](outputs/ClimX-V19/V19-file-verification.json)

## Kaggle main track

2026년 12월 13일 한국 시간으로 V19 채점 직후 [제출 내역](https://www.kaggle.com/competitions/climx-main-track/submissions)과 [공개 리더보드](https://www.kaggle.com/competitions/climx-main-track/leaderboard)에서 확인한 기록이다. V17보다 **0.00059점** 올랐고 당시 순위는 93위에서 **83위**로 바뀌었다. 당시 3위는 0.11072점으로 격차는 **0.00726점**이었다.

| 버전 | 공개 점수 | 직전 제출 대비 | 주요 변경 |
|---|---:|---:|---|
| [V1](outputs/ClimX-Submission/ClimX-제출-검증.md) | 0.01564 | — | 과거 날씨에서 유사한 해를 골라 원해상도 예측 |
| [V2](outputs/ClimX-V2/ClimX-v2-분석.md) | 0.06169 | +0.04605 | 온실가스 입력으로 온난화 경로를 추정하고 지역별 변화 학습 |
| [V4](outputs/ClimX-V4/ClimX-V4-검증.md) | 0.09774 | +0.03605 | 계절별 기온 분포와 강수 임계값 보정 |
| [V7](outputs/ClimX-V7/ClimX-V7-검증.md) | 0.10193 | +0.00419 | 건조·강우 지속 기간과 5일 누적 강수 반영 |
| [V9](outputs/ClimX-V9/ClimX-V9-검증.md) | 0.10162 | −0.00031 | 에어로졸 강제력에 따른 강우 빈도·강도 보정 |
| [V16](outputs/ClimX-V16/ClimX-V16-검증.md) | 0.10264 | +0.00102 | 온난화 정도에 따라 계절별 기온 보정을 점진적으로 적용 |
| [V17](outputs/ClimX-V17/ClimX-V17-검증.md) | 0.10287 | +0.00023 | 일 최저기온의 지역별 장기 분포 재학습 |
| [V19](outputs/ClimX-V19/ClimX-V19-검증.md) | **0.10346** | **+0.00059** | 기온 보정의 적용 범위를 제한하고 앙상블을 96개로 확대 |

표에는 실제 제출한 버전만 담았다. 공개 점수는 위 날짜의 기록이며 최종 비공개 순위는 포함하지 않는다.

## V19가 예측하는 과정

1. SSP1-2.6, SSP3-7.0, SSP5-8.5의 날씨와 과거 자료에서 온난화에 따른 지역별 변화를 학습한다. SSP2-4.5에서는 강제력 입력만 사용한다.
2. 시나리오별로 24개, 38개, 34개의 서로 다른 날씨 연도를 선택한다. [연도별 배정표](records/v19/native/ssp245/96/configuration.json)에 각 앙상블 구성원의 원본을 기록했다.
3. 일별 평균·최저·최고 기온, 강수, 비습, 해면기압, 지상풍속을 위도별로 나누어 생성한다. 첫해에는 학습 시나리오가 공유하는 초기 상태를 반영한다.
4. 각 실현값의 일별 날씨에 [공식 지표 코드](https://github.com/IPL-UV/ClimX/blob/142de0941414cf4b113dd44d2187b46aa53b5ae2/src/indices_xclim.py)를 적용한 뒤 연간 지표를 동일 가중치로 평균한다. [제출 파일 조립 코드](climx-lite/work/improvement-v19/package_v19.py)가 전체 4,755,456행을 검사한다.

## 같은 조건에서 비교한 로컬 검증

학습 시나리오를 하나씩 통째로 보류하고 AR6 육지 46개 권역의 원해상도 격자 1,746곳에서 nNSE를 계산했다. V18 보고서의 검증은 48개 실현값을 썼다. 아래 비교에서는 V18 설정을 64개로 다시 실행해 V19와 같은 격자와 기간을 사용했다.

| 평가 범위 | 64개 | 96개 | 변화 |
|---|---:|---:|---:|
| 2015–2100년 전체 | 0.14834338 | 0.14898849 | +0.00064511 |
| 2015–2099년 전체 | 0.10111949 | 0.10206737 | +0.00094789 |
| 2015–2100년 기온 9개 | 0.25131066 | 0.25174790 | +0.00043724 |
| 2015–2100년 강수 6개 | −0.00610755 | −0.00515064 | +0.00095691 |

2100년은 364일로 끝나므로 마지막 해를 제외한 결과도 기록했다. 시나리오 평균에서 15개 지표 중 13개가 개선됐다. 서리일과 생육기간은 하락했고, SSP5-8.5의 전체 점수도 2100년을 포함하면 0.00007171점 낮아졌다. 강수 지표 평균은 여전히 음수다. [시나리오·기간별 원자료](outputs/ClimX-V19/V19-paired-validation.json)

## 저장소만으로 검증하기

저장소 루트에서 Python 3.11 이상으로 실행한다. 패키지 설치나 데이터 다운로드는 필요하지 않다.

```sh
python3 tools/verify.py
```

제출 당시의 모델 코드 84개, 실행 설정 9개, 타일 기록 146개를 대조하고 세 시나리오별 수치로 평균과 증감을 다시 계산한다. [재현 가이드](REPRODUCE.md)에는 공식 코드 6개와 Parquet을 추가로 확인하는 방법, 경량판 실행법, 기존 계산 결과를 이용한 V19 재조립 방법이 있다.

## 나머지 실험 기록

| 단계 | 검증 보고서 |
|---|---|
| 공식 경량판 | [실행 시간](outputs/ClimX-lite/notebook-timing.json) · [파일 검사](outputs/ClimX-lite/verification.json) |
| 학습 시나리오와 분포 보정 | [V3 앙상블](outputs/ClimX-V3/ClimX-V3-검증.md) · [V5 극값](outputs/ClimX-V5/ClimX-V5-검증.md) · [V6 SSP5-8.5 추가](outputs/ClimX-V6/ClimX-V6-검증.md) |
| 과거 자료와 초기 상태 | [V8 과거 기온](outputs/ClimX-V8/ClimX-V8-검증.md) · [V10 초기 상태](outputs/ClimX-V10/ClimX-V10-검증.md) |
| 지역·계절별 반응 | [V11 기온 편향](outputs/ClimX-V11/ClimX-V11-검증.md) · [V12 우기](outputs/ClimX-V12/ClimX-V12-검증.md) · [V13 장기 추세](outputs/ClimX-V13/ClimX-V13-검증.md) |
| 온도 임계값과 적용 범위 | [V14 임계값](outputs/ClimX-V14/ClimX-V14-검증.md) · [V15 저온난화 보정](outputs/ClimX-V15/ClimX-V15-검증.md) · [V18 온난화 범위](outputs/ClimX-V18/ClimX-V18-검증.md) |

[ClimX 주최 측](https://ipl-uv.github.io/ClimX/)의 [공식 스타터](https://github.com/IPL-UV/ClimX/tree/142de0941414cf4b113dd44d2187b46aa53b5ae2)와 [NorESM2-MM 데이터](https://huggingface.co/datasets/isp-uv-es/ClimX/tree/262ab0501be8808e909e768e489926356f6639e8)는 각각의 출처에서 받는다. Git에는 프로젝트 코드와 검증 기록을 담았고, 원본 데이터와 학습 캐시, 재현 ZIP, 제출용 Parquet은 별도 보관한다.
