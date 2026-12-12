# Run guide

[ClimX Emulator](README.md) · [한국어](REPRODUCE.md)

Run the commands from the repository root. Each experiment uses its own directory under `runs/`. The [setup tool](tools/prepare_run.py) refuses to overwrite existing runs.

| Goal | Inputs you need |
|---|---|
| [Check the records](#check-the-records) | A clone and Python 3.11 or newer |
| [Train the lite model](#run-the-lite-baseline) | The public starter kit and seven lite files |
| [Rebuild the plots](#rebuild-the-figures) | Saved scores for the chart, archived files for the map and calendar counts |
| [Reassemble V19](#reassemble-v19) | The original V19 index tiles, reference tiles and V18 comparisons |
| [Rerun V19 inference](#rerun-v19-inference) | Previously fitted parameters and several hundred GB of intermediate arrays |

The last two paths use the original experiment archive. The public training data alone do not contain these intermediate files. A complete rebuild from raw NetCDF has not been tested.

## Check the records

```sh
python3 tools/verify.py
```

The [verifier](tools/verify.py) checks the hashes of the model sources and configurations, verifies donor assignments and training splits, and recomputes aggregate scores from the saved fold results. It skips the six official source files unless you specify `--upstream`. To check a single V19 file, run `python3 tools/verify.py --submission path/to/submission_climx_native_v19.parquet`.

## Set up Python

The original experiments used Python 3.11.14. The commands below assume a macOS or Linux shell with Git and curl. See the [direct requirements](climx-lite/work/requirements-lite.txt) and [original environment](climx-lite/work/environment-resolved.txt).

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r climx-lite/work/requirements-lite.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
```

The setup tool checks out [IPL-UV/ClimX at 142de094](https://github.com/IPL-UV/ClimX/tree/142de0941414cf4b113dd44d2187b46aa53b5ae2). The downloads use [isp-uv-es/ClimX at 262ab050](https://huggingface.co/datasets/isp-uv-es/ClimX/tree/262ab0501be8808e909e768e489926356f6639e8).

## Run the lite baseline

After [setting up Python](#set-up-python), run the organizer’s neural network on the 12 × 18 grid. The [download](outputs/ClimX-lite/download-timing.json) is about 708 MB. Five epochs and export took [about 23 minutes](outputs/ClimX-lite/notebook-timing.json) in the original run.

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

Look in `runs/lite/outputs/ClimX-lite/` for the executed notebook and Parquet. The [original lite output](outputs/ClimX-lite/verification.json) passed format checks, but predicted zero heavy-rain days (R10mm) in every row. This run tests the workflow. It uses a different model from V19.

## Rebuild the figures

The [chart script](docs/figures/render.py) needs NumPy and Matplotlib for the paired comparison alone. After [setting up Python](#set-up-python), the following command regenerates `docs/figures/v19-skill.png` from the checked-in [paired validation scores](outputs/ClimX-V19/V19-paired-validation.json).

```sh
python docs/figures/render.py
```

With [the original archive](#configure-the-archive), you can also regenerate the map and [growing season counts](docs/figures/calendar.json). This command overwrites all three generated files under `docs/figures/`.

```sh
CACHE="$(git config --local --get climx.cacheRoot)"
python docs/figures/render.py --cache-root "$CACHE"
```

The script verifies the V19 Parquet checksum, restores the year–latitude–longitude grid, takes the 2080–2099 mean of TXx and converts kelvin to °C. The Equal Earth map shows the native cells. For GSL, the script applies the official ground-truth variance cutoff to each held-out scenario twice, with and without 2100. One land cell can contribute once per scenario.

## Configure the archive

This section and the two that follow require local experiment files outside this repository. Set `climx.cacheRoot` to the parent of the archived `climx-lite/work/` and `outputs/` directories. Keep those inputs in place because the isolated runs read them via symbolic links.

```sh
git config --local climx.cacheRoot /absolute/path/to/experiment
```

To verify the official sources and all 20 Parquet hashes, run the following check.

```sh
CACHE="$(git config --local --get climx.cacheRoot)"
python3 tools/verify.py --upstream "$CACHE/climx-lite/work/upstream" --outputs "$CACHE/outputs"
```

[The input list](tools/prepare_run.py) records the relative paths under `FEATURES`, `PARAMETERS` and `REFERENCE`. The [original preparation scripts](REPRODUCE.md#입력의-출처) cover the separate stages. Some early scripts assume their version’s original directory layout.

## Reassemble V19

Use the Python environment and archive configured above. This path verifies each cached prediction tile against its stored checksum and reruns the official comparison on the three held-out scenarios.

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

The assembly step compares the 64-member replay with V18 and checks the two 96-member runs for the tile starting at latitude index 130. They use 85-year and 11-year partitions. The [original submission](outputs/ClimX-V19/V19-file-verification.json) contained 4,755,456 rows and 158,962,141 bytes. The last command checks the rebuilt file against the recorded SHA-256 digest.

## Rerun V19 inference

This path generates new V19 tiles from earlier experiments’ feature caches and fitted parameters. It does not need the previous V19 tiles. Reduce `--workers` if memory is limited.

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

The original run took about 1 h 51 min for 48 validation tiles and 4 h 27 min for 96 native tiles, with extra workers assisting on some tiles. To resume, rerun the relevant `run_v19.py` command in the prepared directory. The runner checks both the configuration and output hashes before reusing a tile.
