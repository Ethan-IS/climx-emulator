# ClimX Emulator

**English** · [한국어](README.ko.md) · [Run guide](REPRODUCE.en.md) · [V19 source](climx-lite/work/improvement-v19/run_v19.py) · [Results](#kaggle-main-track)

ClimX Emulator simulates **86 years of daily weather** (2015–2100) on the native 192 × 288 grid of [NorESM2-MM](https://ipl-uv.github.io/ClimX/). Given the climate forcings for SSP2-4.5, it builds 96 possible weather histories and measures 15 extreme climate indices in each one.

![V19 model output for SSP2-4.5. Mean annual peak temperatures in 2080–2099 are highest across northern Africa, the Arabian Peninsula and inland Australia.](docs/figures/v19-txx.png)

*Each cell shows the hottest day’s temperature (TXx), averaged over 20 years and 96 simulations from the [V19 submission](outputs/ClimX-V19/V19-file-verification.json).*

## Try it in a fresh clone

With **Python 3.11+**, you can check the experiment records without installing packages or downloading climate data.

```sh
git clone https://github.com/Ethan-IS/climx-emulator.git
cd climx-emulator
python3 tools/verify.py
```

The [verifier](tools/verify.py) checks 84 model source files, 9 run configurations and 146 tile records. It uses the saved scores for three held-out scenarios to compare 64 and 96 ensemble members.

```text
2015-2100 local mean nNSE 0.14834338 -> 0.14898849 (+0.00064511)
2015-2099 local mean nNSE 0.10111949 -> 0.10206737 (+0.00094789)
```

To train a model from public inputs, [run the official lite baseline](REPRODUCE.en.md#run-the-lite-baseline). **Full V19 inference requires intermediate files from earlier experiments.** This repository includes the source, settings and checksums. The large weather arrays, fitted parameter files and Parquet submissions are stored separately.

## Why simulate the weather first?

Suppose two ensemble members produce 6 mm and 18 mm of rain on the same day. Only one reaches the 10 mm threshold. That day contributes **0.5 days** to the ensemble mean of the heavy-rain count (R10mm). Averaging rainfall first would give 12 mm and count **a full day**.

The [ClimX rules](https://ipl-uv.github.io/ClimX/#faq) require the emulator to produce daily weather before computing extreme indices.

1. **Estimate warming.** [Fit global mean temperature](climx-lite/work/improvement-v2/future_model.py#L80) to greenhouse gas forcings and training weather. The target scenario supplies forcings only.
2. **Select weather analogs.** [Find simulated years](climx-lite/work/improvement-v3/model_v3.py#L80) close to the target in both temperature and time. The [96 selected scenario–year pairs](records/v19/native/ssp245/96/configuration.json) come from SSP1-2.6 (24), SSP3-7.0 (38) and SSP5-8.5 (34).
3. **Generate daily fields.** [Process two latitude rows at a time](climx-lite/work/improvement-v19/run_v19.py#L219). Adjust temperature distributions and wet and dry spells by region and season. Generate daily minimum, mean and maximum temperature, precipitation, specific humidity, sea-level pressure and surface wind speed.
4. **Measure extremes.** Apply the [official indices](https://github.com/IPL-UV/ClimX/blob/142de0941414cf4b113dd44d2187b46aa53b5ae2/src/indices_xclim.py) to each member. Take the unweighted mean of the annual indices, then [check all 4,755,456 rows](climx-lite/work/improvement-v19/package_v19.py#L292). A second run with different time partitions matched all 49,536 rows in the audit tile.

## Which extremes improved with a larger ensemble?

V19 improved **13 of 15 indices** on average over 2015–2100. The largest gains came from the longest wet and dry spells. All six precipitation indices improved, though their mean score remained negative (−0.00611 to −0.00515). Scores fell for frost days and growing season length.

Each test withheld one entire scenario from training and analog selection. Both ensembles used the same 1,746 land cells across 46 AR6 regions. We reran the V18 method with 64 members for this comparison. Its [original validation](outputs/ClimX-V18/ClimX-V18-검증.md) used 48.

The [benchmark](https://ipl-uv.github.io/ClimX/#faq) uses normalized Nash–Sutcliffe efficiency (nNSE). Higher scores are better. Each region contributes equally to an index score.

| Local mean nNSE ↑ | 64 members | 96 members | Change |
|---|---:|---:|---:|
| 2015–2100 | 0.14834338 | **0.14898849** | +0.00064511 |
| 2015–2099 | 0.10111949 | **0.10206737** | +0.00094789 |

![Change in mean nNSE for all 15 indices. With 2100 included, growing season length drops by 0.001095. When the series ends in 2099, it gains 0.003253.](docs/figures/v19-skill.png)

**Why report both periods?** The last year has 364 days. The [scorer](https://github.com/IPL-UV/ClimX/blob/142de0941414cf4b113dd44d2187b46aa53b5ae2/rnNSE.py#L305-L312) excludes cells with nearly constant ground truth. Including 2100 made 1,617 additional cell–scenario pairs eligible for growing season length (GSL). In [1,608 of those pairs](docs/figures/calendar.json), the reference value was 365 days every year through 2099, then 364 days in 2100. The two scores therefore cover different sets of cells.

<details>
<summary><strong>Results by held-out scenario</strong> · one small regression with 2100 included</summary>

| Scenario | 64 members | 96 members | Change | Change through 2099 |
|---|---:|---:|---:|---:|
| SSP1-2.6 | 0.04122432 | 0.04198300 | +0.00075869 | +0.00084262 |
| SSP3-7.0 | 0.18223199 | 0.18348034 | +0.00124835 | +0.00135271 |
| SSP5-8.5 | 0.22157382 | 0.22150211 | −0.00007171 | +0.00064833 |

The first three numeric columns cover 2015–2100. Changes use unrounded scores. The validation runs compute the four daily fields that drive the 15 indices. The full SSP2-4.5 run generates all seven fields.

[Raw fold scores](outputs/ClimX-V19/V19-paired-validation.json) · [Index-level report in Korean](outputs/ClimX-V19/ClimX-V19-검증.md) · [Rebuild the figures](REPRODUCE.en.md#rebuild-the-figures)

</details>

<details>
<summary><strong>Index definitions and score changes</strong></summary>

Each value is the three-scenario average of the 96-member score minus the 64-member score.

| Index | Annual measure | 2015–2100 | 2015–2099 |
|---|---|---:|---:|
| TXx | Hottest daytime high | +0.00053074 | +0.00056683 |
| TNn | Coldest nighttime low | +0.00112033 | +0.00110319 |
| SU | Days with highs above 25 °C | +0.00005436 | +0.00014478 |
| TR | Nights with lows above 20 °C | +0.00031876 | +0.00033876 |
| FD | Days with lows below 0 °C | −0.00035555 | −0.00033533 |
| ID | Days with highs below 0 °C | +0.00107923 | +0.00106436 |
| WSDI | Warm spell duration | +0.00089608 | +0.00092014 |
| CSDI | Cold spell duration | +0.00138646 | +0.00138673 |
| GSL | Growing season length | −0.00109526 | +0.00325268 |
| Rx5day | Maximum five-day precipitation | +0.00055382 | +0.00053667 |
| CDD | Longest dry spell | +0.00154742 | +0.00155917 |
| CWD | Longest wet spell | +0.00166121 | +0.00167877 |
| R95p | Precipitation above the 95th percentile | +0.00068205 | +0.00069509 |
| R10mm | Days with at least 10 mm of rain | +0.00088834 | +0.00090002 |
| SDII | Mean precipitation on wet days | +0.00040864 | +0.00040646 |

</details>

## Kaggle main track

**V19 scored 0.10346** on the [public leaderboard](https://www.kaggle.com/competitions/climx-main-track/leaderboard), up 0.00059 from V17. The team moved from 93rd to **83rd** at the time of submission on 13 December 2026 (KST). This is a public snapshot. Kaggle evaluates the hidden SSP2-4.5 target, while the local scores above average three other scenarios.

<details>
<summary><strong>Eight public submissions</strong> · scores and links to the original Korean reports</summary>

| Run | Public nNSE | Change | Main experiment |
|---|---:|---:|---|
| [V1](outputs/ClimX-Submission/ClimX-제출-검증.md) | 0.01564 | — | Historical weather analogs |
| [V2](outputs/ClimX-V2/ClimX-v2-분석.md) | 0.06169 | +0.04605 | Warming response from native training data |
| [V4](outputs/ClimX-V4/ClimX-V4-검증.md) | 0.09774 | +0.03605 | Daily temperature and rain thresholds |
| [V7](outputs/ClimX-V7/ClimX-V7-검증.md) | 0.10193 | +0.00419 | Wet and dry spells, five-day rainfall |
| [V9](outputs/ClimX-V9/ClimX-V9-검증.md) | 0.10162 | −0.00031 | Regional aerosol effects on rain |
| [V16](outputs/ClimX-V16/ClimX-V16-검증.md) | 0.10264 | +0.00102 | Gradual seasonal temperature correction |
| [V17](outputs/ClimX-V17/ClimX-V17-검증.md) | 0.10287 | +0.00023 | Daily minimum temperature distributions |
| [V19](outputs/ClimX-V19/ClimX-V19-검증.md) | **0.10346** | +0.00059 | Conditional temperature correction and 96 members |

Changes compare consecutive submissions and can include several model revisions. Third place was 0.11072 at the V19 snapshot, a gap of 0.00726.

</details>

<details>
<summary><strong>Lite baseline and 11 local experiments</strong> · no public scores</summary>

| Research question | Experiment records |
|---|---|
| Can the lite notebook export the native grid? | [Run time](outputs/ClimX-lite/notebook-timing.json) · [Output checks](outputs/ClimX-lite/verification.json) |
| Which weather years help? | [V3 ensembles](outputs/ClimX-V3/ClimX-V3-검증.md) · [V5 distribution tails](outputs/ClimX-V5/ClimX-V5-검증.md) · [V6 adding SSP5-8.5](outputs/ClimX-V6/ClimX-V6-검증.md) |
| How much history should carry forward? | [V8 historical temperatures](outputs/ClimX-V8/ClimX-V8-검증.md) · [V10 initial conditions](outputs/ClimX-V10/ClimX-V10-검증.md) |
| Where do seasonal biases persist? | [V11 regional bias](outputs/ClimX-V11/ClimX-V11-검증.md) · [V12 wet seasons](outputs/ClimX-V12/ClimX-V12-검증.md) · [V13 long-term trends](outputs/ClimX-V13/ClimX-V13-검증.md) |
| When should temperature corrections apply? | [V14 thresholds](outputs/ClimX-V14/ClimX-V14-검증.md) · [V15 weak warming](outputs/ClimX-V15/ClimX-V15-검증.md) · [V18 warming range](outputs/ClimX-V18/ClimX-V18-검증.md) |

</details>

## Sources

This is an independent entry in the [ClimX benchmark](https://ipl-uv.github.io/ClimX/). It uses the organizers’ [NorESM2-MM data](https://huggingface.co/datasets/isp-uv-es/ClimX/tree/262ab0501be8808e909e768e489926356f6639e8) and [starter code](https://github.com/IPL-UV/ClimX/tree/142de0941414cf4b113dd44d2187b46aa53b5ae2). The [figure script](docs/figures/render.py) reads the archived validation scores, the V19 Parquet and the reference tiles.
