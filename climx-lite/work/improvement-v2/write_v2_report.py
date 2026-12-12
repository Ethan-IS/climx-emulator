"""Create the Korean comparison report from the measured ClimX validation records."""
import json
from pathlib import Path
import sys


def read(dir_path: Path, file: str) -> dict:
    return json.loads((dir_path / file).read_text())


def main() -> None:
    v2 = Path(sys.argv[1])
    ready = Path(sys.argv[2])
    dry = read(v2, "v1-score-components.json")
    validation = read(v2 / "hybrid-validation", "blocked-backtest.json")
    benchmark = validation["scores"]
    scenario = read(v2 / "ssp126-hybrid-check", "run.json")
    forcing = read(v2, "hybrid-forcing-audit.json")
    bad_rain = read(v2 / "ssp126-lite-check", "run.json")
    run = read(ready, "run.json")
    minutes, seconds = divmod(round(run["elapsed_seconds"]), 60)
    full = benchmark["2015-2100"]
    full_old, full_new = full["v1"]["summary"], full["future_spread"]["summary"]
    near_old, near_new = scenario["v1_lite_summary"], scenario["variant_summary"]
    stats = run["verification"]
    delta = full_new["nNSE"] - full_old["nNSE"]
    region_check = v2 / "regional-temperature-check/run.json"
    if region_check.is_file():
        region_trial = json.loads(region_check.read_text())
        region_note = f"""
경량 SSP1-2.6에서 지역별 기온 평균을 추가 보정한 실험의 기온 지표 평균은 {region_trial['temperature_scores']['nNSE']:.5f}였다. 강수 지표를 그대로 둘 때 전체 점수의 증가는 {region_trial['overall_score_implied_by_unchanged_rainfall'] - region_trial['original_total']:.5f}였다. 보정 단계를 적게 쓰는 구성을 최종 후보로 택했다.
"""
    else:
        region_note = ""
    text = f"""# ClimX 메인 트랙 점수 분석과 원해상도 V2

## 기존 로컬 점수와 Kaggle 점수

기존 파일의 Kaggle 공개 점수는 **0.01564**였다. 제출 당시 3위는 **0.11036**으로, 차이는 **0.09472점**이었다. 이전 로컬 **0.09783**은 SSP3-7.0을 통째로 가린 검증에서 나온 값이다. 대회는 SSP2-4.5를 채점한다. [공식 검증 설정](https://ipl-uv.github.io/ClimX/) · [Kaggle 리더보드](https://www.kaggle.com/competitions/climx-main-track/leaderboard)

- **장기 온난화 신호.** 같은 기존 모델을 46개 권역의 육상 격자 1,746개에서 다시 채점한 점수는 {full_old['nNSE']:.5f}였다. 같은 예측을 2015–2057년과 2058–2100년으로 나누면 {dry['2015-2057']['v1']['metrics']['nNSE']:.5f}, {dry['2058-2100']['v1']['metrics']['nNSE']:.5f}였다. 기존 모델이 추정한 처음 10년과 마지막 10년의 전 지구 평균 기온 차이는 SSP3-7.0의 2.38°C, SSP2-4.5의 1.43°C였다. 시계열 분산을 기준으로 정규화하는 nNSE는 장기 추세가 약할 때 지역별 오차에 더 민감하다. [공식 채점 코드](https://github.com/IPL-UV/ClimX/blob/142de0941414cf4b113dd44d2187b46aa53b5ae2/rnNSE.py)
- **강수와 격자별 평균 편향.** SSP3-7.0에서 기존 모델의 강수 지표 6개가 모두 음수였고 평균은 {full_old['precipitation']:.5f}였다. 오차 분석에서 검증 정답에서 계산한 격자별 시간 평균 편향만 제거하자 점수는 {dry['2015-2100']['oracle_mean_bias_removed']['metrics']['nNSE']:.5f}가 됐다. 이 계산은 공개 검증 정답을 사용해 오차 성분의 크기를 확인하는 진단이다. SSP2-4.5의 실제 정답은 비공개이므로 Kaggle에서의 하락 폭을 원인별로 분해할 수 없다.

## 원해상도 V2

SSP3-7.0의 **192×288 일별 자료**에서 계절별 온도 평균과 변동성, 비가 오는 빈도와 강도를 추정했다. 기온의 전 지구 경로는 이 원해상도 자료와 SSP1-2.6·SSP5-8.5 경량 자료의 전 지구 평균을 함께 써서 학습했다. SSP1-2.6을 가린 기온 경로 검증에서 연간 오차는 {forcing['ssp126']['native_only']['rmse_K']:.3f}°C에서 {forcing['ssp126']['extra_lite']['rmse_K']:.3f}°C로 감소했다.

V2는 각 시나리오의 온실가스 입력에 따라 원해상도 일별 날씨 7개를 12회 생성한다. 일별 예측을 공식 코드에 넣어 계산한 15개 지표를 실현 간에 산술평균했다. 지역별 학습에는 SSP3-7.0 원해상도 자료를, 전 지구 평균 기온 경로에는 세 시나리오의 공개 자료를 사용했다. [공식 데이터와 제출 규정](https://ipl-uv.github.io/ClimX/)

## 검증 결과

| 검증 | 기존 nNSE | V2 nNSE |
|---|---:|---:|
| SSP3-7.0 원해상도, 86년 전체에 걸친 평가 연도 | {full_old['nNSE']:.5f} | **{full_new['nNSE']:.5f}** |
| SSP3-7.0 원해상도, 2015–2057년 | {benchmark['2015-2057']['v1']['summary']['nNSE']:.5f} | {benchmark['2015-2057']['future_spread']['summary']['nNSE']:.5f} |
| SSP3-7.0 원해상도, 2058–2100년 | {benchmark['2058-2100']['v1']['summary']['nNSE']:.5f} | {benchmark['2058-2100']['future_spread']['summary']['nNSE']:.5f} |
| SSP1-2.6 전체 보류, 공식 경량 격자 | {near_old['nNSE']:.5f} | {near_new['nNSE']:.5f} |

V2는 SSP3-7.0에서 5년 단위로 평가 연도의 일별 자료를 빼고 학습했다. 기존 모델은 해당 시나리오 전체를 보류했으므로 **{delta:+.5f}점** 차이에는 학습 범위의 영향도 있다. 이 원해상도 검증에서 기온 지표 평균은 {full_old['temperature']:.5f}에서 {full_new['temperature']:.5f}로, 강수 지표 평균은 {full_old['precipitation']:.5f}에서 {full_new['precipitation']:.5f}로 변했다.

별도 SSP1-2.6 검증에서는 원해상도 일별 예측을 공식 경량 자료와 동일한 16×16 격자 평균으로 변환한 뒤 지표를 계산했다. 강수는 {near_old['precipitation']:.5f}에서 {near_new['precipitation']:.5f}로 개선됐고, 기온은 {near_old['temperature']:.5f}에서 {near_new['temperature']:.5f}로 낮아졌다. 일별 강수의 평균 빈도와 강도에 추가 편향 보정을 적용한 후보는 전체 {bad_rain['variant_summary']['nNSE']:.5f}로 하락해 제외했다.
{region_note}
## 제출 파일 검증

- `{stats['filename']}`
- {stats['rows']:,}행, 15개 지표, {stats['bytes']:,}바이트, 전체 행 ID 연속성과 유한값 검증
- SHA-256 `{stats['sha256']}`
- M4 Pro에서 최종 모델 학습과 원해상도 생성·검증에 {minutes}분 {seconds}초
- 모형의 두 실현과 9개 원해상도 격자를 표본 검증했다. 86개 연도에 걸쳐 공식 함수를 그대로 적용한 값과 연도 묶음으로 계산한 값이 15개 지표에서 일치했다.

새 파일의 SSP2-4.5 Kaggle 점수와 순위는 미측정 상태다.
"""
    (v2 / "ClimX-점수-분석과-V2.md").write_text(text)


if __name__ == "__main__":
    main()
