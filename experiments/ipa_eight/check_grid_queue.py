"""Run CPU B0 checks as verified release files become available."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent


def record(event, **fields):
    print(json.dumps({"event": event, "utc": datetime.now(timezone.utc).isoformat(), **fields}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset-deadline", type=int, default=3600)
    parser.add_argument("--skip", nargs="*", default=[])
    args = parser.parse_args()
    configs = json.loads((HERE / "grid_units.json").read_text())
    axes = json.loads((HERE / "grid_axes.json").read_text())
    todo = {unit: section for unit, section in configs.items() if not section.get("blocked") and unit not in args.skip}
    args.output.mkdir(parents=True, exist_ok=False)
    stop = time.monotonic() + args.asset_deadline
    counted_axes = set()
    code = 0
    while todo and time.monotonic() < stop:
        completed = []
        for unit, section in todo.items():
            assets = section["assets"]
            axis = axes[assets["axis"]]
            if not (Path(assets["checkpoint"]).is_file() and Path(axis["sid"]).is_file()
                    and Path(axis["data"]).is_dir()):
                continue
            argv = [sys.executable, "-B", "-m", "experiments.ipa_eight.check_grid_route",
                    "--unit", unit, "--output", str(args.output / unit)]
            if assets["axis"] not in counted_axes:
                argv.append("--check-test-input-count")
            record("started", unit=unit, argv=argv)
            with (args.output / f"{unit}.log").open("x") as log:
                try:
                    result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=900)
                    exit_code = result.returncode
                except subprocess.TimeoutExpired:
                    exit_code = 124
            record("finished", unit=unit, exit_code=exit_code)
            if exit_code:
                code = 1
            else:
                counted_axes.add(assets["axis"])
            completed.append(unit)
        for unit in completed:
            del todo[unit]
        if todo and not completed:
            time.sleep(12)
    if todo:
        record("asset_wait_expired", units=list(todo))
    return code or bool(todo)


if __name__ == "__main__":
    raise SystemExit(main())
