"""Create an isolated ClimX workspace. Never write into the source experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("climx-lite/work")
STARTER = "https://github.com/IPL-UV/ClimX.git"
COMMIT = "142de0941414cf4b113dd44d2187b46aa53b5ae2"

# Read-only inputs for the original V19 daily model and the paired comparison.
FEATURES = (
    "data/lite",
    "data/native/cache",
    "data/native/future-v3",
    "data/native/future-v3-threshold-v4",
    "data/native/future-v3-weather-moments-v5",
    "data/native/future-v3-temperature-events",
    "data/native/future-v3-rain-spells-v7",
    "data/native/historical-temperature-v8",
    "data/native/regional-aerosols-v9",
    "improvement-v10/start-weather",
    "improvement-v11/bias-model/native-temperature-statistics",
    "improvement-v12/native-rain-statistics",
    "improvement-v13/coldest-daily-minimum",
    "improvement-v13/weather-distributions",
    "improvement-v14/threshold-training",
    "improvement-v15/native-seasonal-bias",
    "improvement-v15/curve-validation",
)
REFERENCE = (
    "improvement-v4/native-ssp126/tile-*-truth.nc",
    "improvement-v4/native-ssp370/tile-*-truth.nc",
    "improvement-v9/reference-ssp585/tile-*-truth.nc",
    "improvement-v18/final-check/pilot",
    "improvement-v18/final-check/replication",
)
PARAMETERS = (
    "improvement-v7/native-final/tile-*-rain-parameters.npz",
    "improvement-v7/validation-ssp126/tile-*-rain-parameters.npz",
    "improvement-v7/validation-ssp370/tile-*-rain-parameters.npz",
    "improvement-v9/validation-ssp585/tile-*-aerosol-parameters.npz",
)


def starter(work: Path, source: Path | None) -> None:
    # Check out real files so run_v19.hashes() can validate their relative paths.
    local = source / WORK / "upstream" if source else None
    repo = str(local) if local and (local / ".git").exists() else STARTER
    path = work / "upstream"
    subprocess.run(["git", "clone", "--quiet", "--no-checkout", "--no-hardlinks", repo, str(path)],
                   check=True)
    subprocess.run(["git", "-C", str(path), "checkout", "--quiet", "--detach", COMMIT], check=True)


def install_sources(dest: Path) -> Path:
    work = dest / WORK
    for pattern in ("*.py", "improvement*/*.py", "improvement*/*/*.py",
                    "requirements-lite.txt", "environment-resolved.txt"):
        for src in (ROOT / WORK).glob(pattern):
            if src.is_symlink() or not src.is_file():
                continue
            target = work / src.relative_to(ROOT / WORK)
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, target)
    return work


def link_inputs(source: Path, work: Path, patterns: tuple[str, ...]) -> None:
    for pattern in patterns:
        matches = list(source.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"Missing experiment input under {source}: {pattern}")
        for src in matches:
            target = work / src.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(src.resolve(strict=True), target_is_directory=src.is_dir())


def stage_v19(source: Path, dest: Path, mode: str) -> None:
    work = dest / WORK
    prior = dest / "outputs/ClimX-V18"
    prior.mkdir(parents=True)
    for name in ("V18-file-verification.json", "V18-paired-validation.json"):
        shutil.copyfile(ROOT / "outputs/ClimX-V18" / name, prior / name)
    v18 = json.loads((prior / "V18-file-verification.json").read_text())["filename"]
    link_inputs(source, dest, ("outputs/ClimX-V18/" + v18,))
    history = work / "improvement-v17/final-validation"
    history.mkdir()
    shutil.copyfile(ROOT / "outputs/ClimX-V17/V17-paired-validation.json", history / "run.json")
    link_inputs(source / WORK, work, REFERENCE)
    if mode == "native":
        shutil.copytree(ROOT / "records/inputs", work, dirs_exist_ok=True)
        link_inputs(source / WORK, work, FEATURES + PARAMETERS)
        return

    # Materialize the exact per-tile receipts from Git. Only the binary indices
    # come from the existing workspace. package_v19 verifies each digest on read.
    records = ROOT / "records/v19"
    for key, receipts in json.loads((records / "tiles.json").read_text()).items():
        folder = work / "improvement-v19" / key
        folder.mkdir(parents=True)
        shutil.copyfile(records / key / "configuration.json", folder / "configuration.json")
        for row in receipts:
            stem = f"tile-{row['row']:03d}"
            (folder / f"{stem}-complete.json").write_text(json.dumps(row) + "\n")
            src = source / WORK / "improvement-v19" / key / f"{stem}-indices.nc"
            (folder / src.name).symlink_to(src.resolve(strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory, e.g. runs/replay")
    parser.add_argument("--mode", choices=["lite", "replay", "native"], required=True)
    parser.add_argument("--cache-root", type=Path,
                        help="Existing experiment root with climx-lite/work and outputs")
    args = parser.parse_args()
    dest = args.destination.resolve()
    source = args.cache_root.resolve() if args.cache_root else None
    if args.mode != "lite" and source is None:
        parser.error("replay and native require --cache-root")
    if source and not (source / WORK).is_dir():
        parser.error("expected climx-lite/work under --cache-root")
    if dest.exists() or (source and dest.is_relative_to(source)):
        parser.error("choose a new directory outside the experiment cache")
    dest.mkdir(parents=True)
    work = install_sources(dest)
    if args.mode != "lite":
        stage_v19(source, dest, args.mode)
    starter(work, source)
    print(f"Prepared {args.mode} in {work}")


if __name__ == "__main__":
    main()
