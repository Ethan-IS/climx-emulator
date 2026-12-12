"""Compare larger equal-weight daily ensembles on the three published lite holdouts."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import xarray as xr

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "improvement-v2"))
from native_inputs import WORK as DATA_WORK
from climx_analog import TRAIN_SCENARIOS, official_file, score_indices, skill_summary, write_json
from climx_native import Tile
from future_model import analog_plan, learn_gmst
from future_runner import Job, accumulate_indices, projected_calendar


def predict(target: str, output: Path) -> tuple[str, dict]:
    started = time.perf_counter()
    lite = DATA_WORK / "data/lite"
    stats = WORK / "improvement-v2/lite-probe"
    training = tuple(name for name in TRAIN_SCENARIOS if name != target)
    state = learn_gmst(training, target, native=stats, lite=lite)
    with xr.open_dataset(official_file(lite, "hist_train_1932_2014")) as raw:
        history = raw[["tasmin", "tasmax", "pr"]].isel(forcing_scenario=0, drop=True).sel(time=slice("1961","1990")).load()
    with xr.open_dataset(WORK / "improvement/lite-validation-16" / f"{target}_lite_truth_indices.nc") as dataset:
        truth = dataset.load().fillna(0)
    tile = Tile(stats, stats, output, target, tuple(range(len(history.lat))), tuple(range(len(history.lon))), 0, False, 2, .65)
    scores, donors = {}, {}
    for count in (12, 24):
        config = analog_plan(state, training, count, matched=False)
        job = Job(tile, training, state, {"fixed":config}, ("future_spread",), False, False)
        indices, _ = accumulate_indices(job, projected_calendar(), history, statistics_root=stats)
        scores[str(count)] = skill_summary(score_indices(truth, indices["future_spread"]))
        donors[str(count)] = set(config.entries)
        print(target, count, scores[str(count)], f'{time.perf_counter()-started:.1f}s', flush=True)
    row = {"scores":scores, "donor_overlap":len(donors["12"].intersection(donors["24"])),
           "training":list(training), "seconds":time.perf_counter()-started}
    return target, row


def main() -> None:
    out = Path(sys.argv[1])
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        tasks = [pool.submit(predict, target, out.parent) for target in TRAIN_SCENARIOS]
        results = dict(task.result() for task in as_completed(tasks))
    average = {str(n): {key:float(np.mean([row["scores"][str(n)][key] for row in results.values()]))
                         for key in ("nNSE", "temperature", "precipitation")} for n in (12,24)}
    write_json(out, {"folds":results,"macro_average":average})
    print("macro", average, flush=True)


if __name__ == "__main__":
    main()
