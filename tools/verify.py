"""Verify the tracked ClimX records offline. Requires Python 3.11 or newer."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "climx-lite/work"
OUT = ROOT / "outputs"
RECORDS = ROOT / "records/v19"
FOLDS = ("ssp126", "ssp370", "ssp585")
NATIVE = "native/ssp245/96"
ROWS = 86 * 192 * 288


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path, expected: str) -> None:
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    check(actual == expected, f"SHA-256 mismatch for {path}")


def verify_artifact(path: Path, proof: dict) -> None:
    check(path.stat().st_size == proof["bytes"], f"Size mismatch for {path}")
    digest(path, proof["sha256"])


def archive(outputs: Path | None) -> dict:
    if outputs:
        lite = read(OUT / "ClimX-lite/verification.json")
        lite_file = outputs / "ClimX-lite/submission_climx_lite_nn.parquet"
        digest(lite_file, lite["sha256"])
    for version in range(1, 20):
        folder = "ClimX-Submission" if version == 1 else f"ClimX-V{version}"
        proof = read(OUT / folder / f"V{version}-file-verification.json")
        check(proof["rows"] == ROWS and len(set(proof["index_columns"])) == 15, folder)
        if outputs:
            verify_artifact(outputs / folder / proof["filename"], proof)
    if outputs:
        print("Lite and V1–V19 Parquet hashes match.")
    return proof


def sources(proof: dict, upstream: Path | None) -> None:
    counts = Counter()
    for name, stamp in proof["model_sources"].items():
        path = Path(name)
        if path.parts[0] == "upstream":
            counts["official"] += 1
            if upstream:
                digest(upstream / path.relative_to("upstream"), stamp)
        else:
            counts["local"] += 1
            digest(WORK / path, stamp)
    check(counts == {"local": 84, "official": 6}, "Unexpected source manifest")
    status = "verified" if upstream else "skipped (use --upstream)"
    print(f"84 model sources verified. Six starter files {status}.")


def verify_runs(proof: dict, validation: dict) -> None:
    tiles = read(RECORDS / "tiles.json")
    keys = {f"paired/{case}/{n}" for case in FOLDS for n in (64, 96)}
    check(set(tiles) == keys | {NATIVE, "replay/ssp245/64", "audit/ssp245/96"}, "Missing run")
    for key, items in tiles.items():
        mode, case, count = key.split("/")
        n = int(count)
        file = RECORDS / key / "configuration.json"
        cfg = read(file)
        check(cfg["sources"] == proof["model_sources"] and cfg["release"] == proof["data_revision"], key)
        train = [s for s in FOLDS if s != case]
        check(cfg["target"] == case and cfg["train"] == train and cfg["count"] == n, key)
        donors = cfg["donors"]
        check(len(donors) == len(set(map(tuple, donors))) == n, f"Duplicate donors in {key}")
        check(set(cfg["counts"]) == set(train) and Counter(x for x, _ in donors) == cfg["counts"], key)
        check(len(cfg["assignment"]) == 86 and
              all(sorted(row) == list(range(n)) for row in cfg["assignment"]), f"Assignments in {key}")
        policy = "joint-native" if case == "ssp245" else "joint-support-validation"
        prior = ROOT / "records/inputs/improvement-v18" / policy / case / "v18-configuration.json"
        digest(prior, cfg["v18_training_configuration"])
        if mode == "paired":
            digest(file, validation["configuration_sha256"][case][count])
        elif mode == "native":
            digest(file, proof["native_config_sha256"])
            check(cfg["donors"] == proof["donor_years"] and cfg["daily_fields"] == proof["daily_variables"], key)
            check(len(cfg["daily_fields"]) == 7 and len(cfg["latitude"]) == 192 and
                  len(cfg["longitude"]) == 288 and len(cfg["rows"]) == 96, key)
        expected = [130] if mode in ("audit", "replay") else cfg["rows"]
        check([x["row"] for x in items] == expected, f"Tile coverage for {key}")
        fingerprint = hashlib.sha256(file.read_bytes()).hexdigest()
        for entry in items:
            check(entry["config"] == fingerprint and entry["members"] == n and
                  entry["case"] == case and entry["official_daily_indices"], f"Tile metadata for {key}")
    full = next(x for x in tiles[NATIVE] if x["row"] == 130)
    audit = tiles["audit/ssp245/96"][0]
    check(full["sha256"] == audit["sha256"] and full["cells"] * 86 == proof["independently_replayed_rows"],
          "Independent tile replay")
    check(sum(t["cells"] for t in tiles[NATIVE]) * 86 == ROWS, "Native coverage")
    check(not any(proof["numerical_recheck"]["changed"].values()), "Serialized index mismatch")
    print(f"{len(tiles)} run configurations and {sum(map(len, tiles.values()))} tile receipts verified.")


def scores(proof: dict, validation: dict) -> None:
    check(set(validation["folds"]) == set(FOLDS), "Expected three held-out scenarios")
    for period, summary in validation["summary"].items():
        for metric in (*proof["index_columns"], "nNSE", "rain", "temperature"):
            for group in ("64", "96", "delta"):
                mean = fmean(fold[period][group][metric] for fold in validation["folds"].values())
                check(math.isclose(summary[group][metric], mean, abs_tol=1e-12), f"{period} {group} {metric}")
            difference = summary["96"][metric] - summary["64"][metric]
            check(math.isclose(summary["delta"][metric], difference, abs_tol=1e-12), metric)
        gain = summary["delta"]["nNSE"]
        check(math.isclose(proof["comparison_nNSE"][period], gain, abs_tol=1e-12), period)
        if period in ("2015-2100", "2015-2099"):
            print(f"{period} local mean nNSE {summary['64']['nNSE']:.8f} -> "
                  f"{summary['96']['nNSE']:.8f} ({gain:+.8f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="Pinned upstream ClimX checkout")
    parser.add_argument("--outputs", type=Path, help="Original outputs folder containing all 20 Parquet files")
    parser.add_argument("--submission", type=Path, help="Check a single V19 Parquet against the archived digest")
    args = parser.parse_args()
    proof = archive(args.outputs)
    sources(proof, args.upstream)
    path = OUT / "ClimX-V19/V19-paired-validation.json"
    digest(path, proof["paired_validation_sha256"])
    validation = read(path)
    verify_runs(proof, validation)
    scores(proof, validation)
    if args.submission:
        verify_artifact(args.submission, proof)
        print(f"V19 submission matches SHA-256 {proof['sha256']}")


if __name__ == "__main__":
    main()
