"""Evaluate V19 on the held-out scenarios and verify the native submission end to end."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean
import sys

import numpy as np
import pyarrow.parquet as pq
import xarray as xr

from run_v19 import (
    ANCILLARY, ARCHIVE, CLIMX_INDEX_COLUMNS, DATES, FORECAST, HERE, LAT, LON, OUTPUT,
    POLICY, RAIN, TEST_SCENARIO, THERMAL, TRAIN_SCENARIOS, V18, V18_OUT, VARIABLES,
    WORK, baseline_paths, digest, geography, official_score, read, record, rnNSE,
    sampled_score, tile_files,
)
from run_v7 import verify_parquet, write_kaggle_submission_parquet
from package_v8 import verify_audit_rows
sys.path.insert(0, str(V18 / "final-check"))
from regional_check import regional_change

OUT = OUTPUT / "ClimX-V19"
FILE = "submission_climx_native_v19.parquet"
ORDER = (64, 96)
PERIODS = ((2015, 2100), (2015, 2099), (2016, 2100), (2016, 2099), (2016, 2057), (2058, 2099))
OLD_PROOF = read(V18_OUT / "V18-file-verification.json")
V18_FILE = V18_OUT / OLD_PROOF["filename"]


def verified(folder, case, count, subset=None):
    source = folder / case / str(count)
    stamp = source / "configuration.json"
    config = read(stamp)
    checksum = digest(stamp)
    train = [key for key in TRAIN_SCENARIOS if key != case]
    if (config["count"] != count or config["target"] != case or config["train"] != train
            or config["policy"] != POLICY or len(set(map(tuple, config["donors"]))) != count
            or any(k not in train for k,_ in config["donors"])):
        raise ValueError(f"Model or data split mismatch for {source}")
    if any(digest(WORK / key) != value for key,value in config["sources"].items()):
        raise ValueError(f"Model source changed after projection in {source}")
    np.testing.assert_array_equal(np.sort(np.array(config["assignment"]), axis=1),
                                  np.tile(np.arange(count), (len(DATES),1)))
    if case == TEST_SCENARIO and config["daily_fields"] != list(VARIABLES):
        raise ValueError("Incomplete native daily climate field set")
    rows = config["rows"] if subset is None else subset
    for row in rows:
        path = source / f"tile-{row:03d}-{FORECAST}.nc"
        item = read(source / f"tile-{row:03d}-complete.json")
        if (not item["official_daily_indices"] or item["members"] != count or item["case"] != case
                or item["config"] != checksum or item["row"] != row or item["sha256"] != digest(path)):
            raise ValueError(f"Unverified daily index tile {path}")
        if case == TEST_SCENARIO and set(item["auxiliary_ranges"]) != set(ANCILLARY):
            raise ValueError(f"Incomplete ancillary weather in {path}")
    data = tile_files(source, FORECAST, rows)[list(CLIMX_INDEX_COLUMNS)]
    np.testing.assert_array_equal(data.time.dt.year, DATES)
    lat = np.concatenate([config["latitude"][r:r + config["tile_size"]] for r in rows])
    lon = config["longitude"]
    np.testing.assert_allclose(data.lat.values, np.asarray(LAT)[lat], rtol=0., atol=1e-5)
    np.testing.assert_allclose(data.lon.values, np.asarray(LON)[lon], rtol=0., atol=1e-5)
    if not np.isfinite(data.to_array().values).all():
        raise ArithmeticError(f"Incomplete output values in {source}")
    return data, config, checksum


def compatible(left, right, fields):
    for key in fields:
        if left[key] != right[key]:
            raise ValueError(f"Mismatched experiment settings for {key}")


def paired_scores(truth, forecast, lat, lon, official=True):
    scores = sampled_score(truth, forecast, lat, lon)
    if official:
        pinned = official_score(truth, forecast, lat, lon)
        np.testing.assert_allclose([scores[key] for key in pinned], list(pinned.values()), atol=1e-8, rtol=0)
        scores = pinned
    scores.update(temperature=fmean(scores[key] for key in THERMAL), rain=fmean(scores[key] for key in RAIN))
    return scores


def check_pilot(case, count, data, truth):
    checks = {}
    for source in ("pilot", "replication"):
        archive = V18 / "final-check" / source
        info = read(archive / f"{case}-{count}.json")
        base = read(ARCHIVE / "run.json")["configuration"][case]
        rows = np.searchsorted(base["latitude_indices"],info["latitude"])
        cols = np.searchsorted(base["longitude_indices"],info["longitude"])
        actual = data.isel(time=slice(1,None), lat=rows, lon=cols)
        with xr.open_dataset(archive / f"{case}-{count}-location.nc") as file:
            forecast = file.load()
        actual, forecast = xr.align(actual, forecast, join="exact")
        differences = {}
        for code in CLIMX_INDEX_COLUMNS:
            deviation = np.abs(actual[code].values - forecast[code].values)
            if deviation.any():
                differences[code] = {"max": float(deviation.max()), "cells": int(np.count_nonzero(deviation))}
        observed = truth.isel(time=slice(1,None),lat=rows,lon=cols)
        grid = np.asarray(info["latitude"]), np.asarray(info["longitude"])
        earlier = sampled_score(observed, forecast, *grid)
        fresh = sampled_score(observed, actual, *grid)
        delta = {name:fresh[name] - earlier[name] for name in earlier}
        checks[source] = {"rows":int(actual.sizes["time"]*len(rows)*len(cols)), "differences":differences,
                          "replay_score_difference":delta}
        print("pilot comparison", case, count, source, "points", delta["nNSE"], "differences", differences, flush=True)
    return checks


def compare():
    folds, pilot_checks, stamps = {}, {}, {}
    controls = read(ARCHIVE / "run.json")["configuration"]
    for case in TRAIN_SCENARIOS:
        source = controls[case]
        lat, lon, land, _, regions = geography(source)
        if int(land.sum()) != 1746 or regions != 46:
            raise ValueError("The evaluation grid differs from the paired V18 sample")
        truth = tile_files(baseline_paths(case)[-1], "truth", source["tile_rows"])
        candidates, configurations = {}, {}
        pilot_checks[case], stamps[case] = {}, {}
        for count in ORDER:
            data, cfg, sha = verified(HERE / "paired", case, count)
            np.testing.assert_array_equal(cfg["latitude"], lat)
            np.testing.assert_array_equal(cfg["longitude"], lon)
            candidates[count], configurations[count], stamps[case][str(count)] = data, cfg, sha
            pilot_checks[case][str(count)] = check_pilot(case, count, data, truth)
        compatible(configurations[64], configurations[96], (
            "train", "release", "policy", "rows", "batch", "forecast_state", "use_location",
            "partition", "sources", "seasonal_bias", "initial_conditions", "source_manifests"))
        fold = {}
        for first,end in PERIODS:
            when = slice(f"{first}-01-01", f"{end}-01-01")
            selected = truth.sel(time=when)
            old, new = (candidates[number].sel(time=when) for number in ORDER)
            prior, after = (paired_scores(selected, forecast, lat, lon, official=first <= 2016 and end>=2099)
                            for forecast in (old, new))
            delta = {key:after[key]-prior[key] for key in prior}
            place = regional_change(selected, old, new, lat, lon)
            np.testing.assert_allclose(delta["nNSE"], place["score_change"], atol=1.e-8, rtol=0)
            fold[f"{first}-{end}"] = {"64":prior, "96":after, "delta":delta, "regions":place}
            print(case, first, end, "nNSE", round(prior["nNSE"], 8), round(after["nNSE"], 8),
                  "delta", round(delta["nNSE"], 8), flush=True)
        folds[case] = fold
    summary = {}
    for period in folds[TRAIN_SCENARIOS[0]]:
        summary[period] = {group: {key:fmean(item[period][group][key] for item in folds.values())
                                   for key in folds[TRAIN_SCENARIOS[0]][period][group]}
                           for group in ("64", "96", "delta")}
    result = {"members": list(ORDER), "land_cells":1746, "regions":46, "folds":folds,
              "summary":summary, "configuration_sha256":stamps, "prior_sample_checks":pilot_checks}
    OUT.mkdir(exist_ok=True,parents=True)
    record(OUT / "V19-paired-validation.json", result)
    return result


def native_rows(data, parquet, offset=0, scored_only=False):
    cells = len(LAT) * len(LON)
    begin = offset * len(LON)
    width = data.sizes["lat"] * len(LON)
    mask = rnNSE._decode_mask()[0].ravel()[begin:begin+width] >= 0
    touched = dict.fromkeys(CLIMX_INDEX_COLUMNS,0)
    maximum = dict.fromkeys(CLIMX_INDEX_COLUMNS, 0.)
    first_year = dict.fromkeys(CLIMX_INDEX_COLUMNS, 0)
    relative = dict.fromkeys(CLIMX_INDEX_COLUMNS, 0.)
    total = 0
    expected = {k:data[k].transpose("time","lat","lon").values.reshape(len(DATES),-1) for k in CLIMX_INDEX_COLUMNS}
    for block in pq.ParquetFile(parquet).iter_batches(batch_size=131072):
        ids = block.column("row_id").to_numpy()
        years = ids // cells
        location = ids % cells - begin
        chosen = (location>=0) & (location<width)
        if scored_only:
            chosen[chosen] = mask[location[chosen]]
        if not np.any(chosen):
            continue
        for key in CLIMX_INDEX_COLUMNS:
            old = block.column(key).to_numpy()[chosen]
            new = expected[key][years[chosen],location[chosen]]
            diff = np.abs(old-new)
            touched[key] += int(np.count_nonzero(diff))
            first_year[key] += int(np.count_nonzero(diff[years[chosen] == 0]))
            maximum[key] = max(maximum[key], float(diff.max()))
            relative[key] = max(relative[key], float(np.max(diff / np.maximum(np.abs(old), 1.e-6))))
        total += int(chosen.sum())
    target = int(mask.sum() if scored_only else width) * len(DATES)
    if total != target:
        raise ValueError("Lost grid rows in the Parquet comparison")
    return {"rows":total, "changed":touched, "first_year":first_year,
            "max_absolute":maximum, "max_relative":relative}


def audit():
    if digest(V18_FILE) != OLD_PROOF["sha256"]:
        raise ValueError("Unexpected V18 artifact")
    offset = 130
    previous, before, _ = verified(HERE / "replay", TEST_SCENARIO, 64, [offset])
    native, full, _ = verified(HERE / "native", TEST_SCENARIO, 96, [offset])
    independent, check, _ = verified(HERE / "audit", TEST_SCENARIO, 96, [offset])
    compatible(before, full, ("policy", "batch", "release", "train", "forecast_state", "sources", "use_location"))
    compatible(full, check, tuple(key for key in full if key != "partition"))
    if full["partition"] == check["partition"]:
        raise ValueError("Native audit must use a different partition of the year axis")
    xr.testing.assert_equal(native, independent)
    reference = native_rows(previous, V18_FILE, offset=offset, scored_only=True)
    print("Native 64-member replay against V18", reference, flush=True)
    print("Independent 96-member replay", offset, full["partition"], check["partition"], flush=True)
    receipt = {"v18_replay":reference, "native_tile":offset,
               "partitions":[full["partition"],check["partition"]], "official_replay_equal":True}
    record(HERE / "replay-check.json", receipt)
    return independent, receipt


def report(validation, proof):
    mean = validation["summary"]
    labels = {"ssp126":"SSP1-2.6", "ssp370":"SSP3-7.0", "ssp585":"SSP5-8.5"}
    donors = proof["donors"]
    lines = ["# ClimX 원해상도 V19 검증", "",
             "V18의 날씨 표본을 64개에서 96개로 늘린 효과를 확인했다. 각 보류 시나리오의 날씨를 학습과 "
             "표본 선택에서 제외하고 같은 AR6 육지 46개 권역의 원해상도 격자 1,746곳을 평가했다. "
             "두 모델은 모두 V18의 계절별 기온 보정 기준과 강수 모델을 사용했다. "
             "기존 V18 보고서는 실현값 48개로 검증했기 때문에 이번에는 제출 파일과 같은 64개로 기준 점수를 다시 계산했다.", "",
             "온난화 경로가 학습 범위에 얼마나 가까운지 연도별로 평가했다. 기간 평균이 90% 이상인 "
             "SSP3-7.0과 제출 대상 SSP2-4.5에 V18의 추가 기온 보정을 적용했다. SSP1-2.6과 SSP5-8.5에는 "
             "기존 V17의 기온 보정 방법을 사용했다.", "",
             "2015년의 초기 상태를 포함해 일별 기온과 강수량을 예측했다. 공식 코드로 각 실현값의 연간 지표를 계산하고 "
             "동일한 가중치로 평균했다. 점수는 로컬 보류 검증의 nNSE로 높을수록 좋다. "
             "[ClimX 공식 평가 규정](https://ipl-uv.github.io/ClimX/#faq)", "",
             "## 같은 시나리오에서 비교한 전체 점수", "",
             "| 시나리오 | 2015–2100년 64개 → 96개 | 변화 | 2015–2099년 64개 → 96개 | 변화 |",
             "|---|---:|---:|---:|---:|"]
    for case,fold in [*validation["folds"].items(),("평균",mean)]:
        parts = [labels.get(case,case)]
        for key in ("2015-2100","2015-2099"):
            period = fold[key]
            parts.extend([f"{period['64']['nNSE']:.8f} → {period['96']['nNSE']:.8f}",f"{period['delta']['nNSE']:+.8f}"])
        lines.append("| " + " | ".join(parts) + " |")
    lines.extend(["", "## 지표별 세 시나리오 평균", "",
                  "| 지표 | 2015–2100년 64개 | 96개 | 변화 | 2015–2099년 변화 |", "|---|---:|---:|---:|---:|"])
    label = {
        "temperature":"기온 9개 평균", "rain":"강수 6개 평균",
        "FD":"서리일(FD)", "TR":"열대야(TR)", "ID":"결빙일(ID)", "SU":"여름일(SU)",
        "TNn":"가장 추운 밤의 기온(TNn)", "TXx":"가장 더운 낮의 기온(TXx)",
        "WSDI":"고온 지속일(WSDI)", "CSDI":"저온 지속일(CSDI)", "GSL":"생육기간(GSL)",
        "Rx5day":"최대 5일 누적 강수량(Rx5day)", "CDD":"최장 연속 건조일(CDD)",
        "CWD":"최장 연속 강우일(CWD)", "R95p":"극한 강수량(R95p)",
        "R10mm":"10mm 이상 강수일(R10mm)", "SDII":"강우일 평균 강수 강도(SDII)",
    }
    for name in ("temperature",*THERMAL,"rain",*RAIN):
        a,b = (mean[k] for k in ("2015-2100","2015-2099"))
        lines.append(f"| {label.get(name,name)} | {a['64'][name]:.8f} | {a['96'][name]:.8f} | "
                     f"{a['delta'][name]:+.8f} | {b['delta'][name]:+.8f} |")
    lines.extend(["", "## 첫해와 기간에 따른 차이", "",
                  "| 기간 | 64개 | 96개 | 변화 |","|---|---:|---:|---:|"])
    for key in ("2016-2100","2016-2099","2016-2057","2058-2099"):
        a=mean[key]
        lines.append(f"| {key.replace('-', '–')} | {a['64']['nNSE']:.8f} | {a['96']['nNSE']:.8f} | "
                     f"{a['delta']['nNSE']:+.8f} |")
    current = validation["folds"]["ssp585"]["2015-2100"]["delta"]
    effect = current["GSL"] / len(CLIMX_INDEX_COLUMNS)
    n_positive = sum(mean["2015-2100"]["delta"][key] > 0 for key in CLIMX_INDEX_COLUMNS)
    pilot = [item for fold in validation["prior_sample_checks"].values()
             for count in fold.values() for item in count.values()]
    max_drift = max(abs(item["replay_score_difference"]["nNSE"]) for item in pilot)
    first = proof["replay"]["v18_replay"]
    pilot_max = max(item["differences"].get("Rx5day", {}).get("max", 0.) for item in pilot)
    if any(count for key,count in first["changed"].items() if key != "Rx5day"):
        raise ValueError("Unexpected changes in the temperature or precipitation replay")
    lines.extend(["", "## 해석과 재현성 확인", "",
                  f"2015–2100년 세 시나리오 평균에서 15개 지표 중 {n_positive}개가 개선됐다. "
                  f"SSP5-8.5에서는 생육기간 지표가 전체 변화에 {effect:+.8f}점, 나머지 14개가 합쳐서 "
                  f"{current['nNSE'] - effect:+.8f}점 기여했다. 공식 자료의 2100년은 364일이라 "
                  "기간에 민감한 지표를 확인하기 위해 2099년까지의 점수도 계산했다.", "",
                  f"앞서 시험한 두 표본의 373개 격자를 다시 계산한 결과, 최대 5일 누적 강수량의 차이는 "
                  f"최대 {pilot_max:.8f}mm, 전체 nNSE 차이는 최대 {max_drift:.3g}점이었다. "
                  f"별도로 SSP2-4.5의 평가 행 {first['rows']:,}개를 64개 구성으로 다시 계산해 기존 V18 파일과 비교했다. "
                  f"14개 지표는 일치했고, 최대 5일 누적 강수량은 {first['max_absolute']['Rx5day']:.8f}mm 이내에서 차이가 났다.", "",
                  "## SSP2-4.5 원해상도 제출 파일", "",
                  f"학습 시나리오에서 SSP1-2.6 {donors['ssp126']}개, SSP3-7.0 {donors['ssp370']}개, "
                  f"SSP5-8.5 {donors['ssp585']}개의 서로 다른 날씨 연도를 선택했다. "
                  f"192×288 격자 전체의 일별 변수 7개를 계산했다. 공식 지표 15개와 행 ID {proof['rows']:,}개를 검사했다. "
                  f"연도 묶음을 바꿔 독립적으로 다시 계산한 {proof['independently_replayed_rows']:,}행이 최종 파일과 일치했다.", "",
                  f"- [Kaggle 제출용 Parquet]({FILE})",
                  "- [시나리오별 수치](V19-paired-validation.json)", "- [파일 검사 기록](V19-file-verification.json)", ""])
    dest=OUT / "ClimX-V19-검증.md"
    tmp=dest.with_suffix(".partial.md")
    tmp.write_text("\n".join(lines),encoding="utf-8")
    tmp.replace(dest)


def package():
    evaluation = OUT / "V19-paired-validation.json"
    validation = read(evaluation)
    for case in TRAIN_SCENARIOS:
        for n in ORDER:
            if digest(HERE/"paired"/case/str(n)/"configuration.json") != validation["configuration_sha256"][case][str(n)]:
                raise ValueError("Paired validation receipt mismatch")
    independent, replay = audit()
    data, config, fingerprint = verified(HERE/"native",TEST_SCENARIO,96)
    if (config["latitude"] != list(range(len(LAT))) or config["longitude"] != list(range(len(LON)))
            or dict(data.sizes) != {"time":86, "lat":192, "lon":288}):
        raise ValueError("Expected the entire native forecast grid")
    dest = OUT / FILE
    pending = dest.with_suffix(".partial.parquet")
    write_kaggle_submission_parquet(data,pending,compression="zstd")
    proof = verify_parquet(pending)
    rechecked = verify_audit_rows(pending,independent,replay["native_tile"])
    compare_actual = native_rows(data, pending)
    if any(compare_actual["changed"].values()):
        raise ValueError("Serialized values differ from daily model outputs")
    before = pq.ParquetFile(V18_FILE)
    if pq.ParquetFile(pending).schema_arrow.remove_metadata() != before.schema_arrow.remove_metadata():
        raise ValueError("The competition schema changed")
    changes = native_rows(data,V18_FILE,scored_only=True)
    proof.update(filename=FILE, target=TEST_SCENARIO, members=config["count"], donors=config["counts"],
                 train=config["train"], daily_variables=config["daily_fields"],
                 comparison_nNSE={p:v["delta"]["nNSE"] for p,v in validation["summary"].items()},
                 paired_validation_sha256=digest(evaluation), native_config_sha256=fingerprint,
                 v18_sha256=OLD_PROOF["sha256"], replay=replay, numerical_recheck=compare_actual,
                 forcing_support=config["response_support"], data_revision=config["release"],
                 model_sources=config["sources"], donor_years=config["donors"],
                 independently_replayed_rows=rechecked, change_from_v18=changes)
    pending.replace(dest)
    record(OUT / "V19-file-verification.json",proof)
    report(validation,proof)
    print("Verified", dest, proof["rows"], proof["sha256"], flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("audit","compare","assemble"))
    action=parser.parse_args().action
    if action=="assemble":
        package()
    elif action=="compare":
        compare()
    else:
        audit()
