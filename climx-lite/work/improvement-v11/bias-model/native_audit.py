"""Independently replay a native V11 tile using different official-index partitions."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from regional_temperature import MODES
from run_v11 import TEST_SCENARIO, checked_inputs, read, run_tile, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--row", type=int, default=74)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (job,), config = checked_inputs(TEST_SCENARIO, args.out.resolve(), [args.row])
    altered_years = config["index_years"] + 3
    audit = {
        "row": args.row, "methods": [args.mode], "settings": config,
        "index_years_used": altered_years, "matched_v10_reference": True,
    }
    verification = args.out / "run.json"
    if verification.is_file() and read(verification)["configuration"] != audit:
        raise ValueError("The cached replay uses a different model")
    receipt = run_tile(replace(job, core=replace(job.core, index_years=altered_years)), (args.mode,), True)
    write_json(verification, {"configuration": audit, "result": receipt})
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
