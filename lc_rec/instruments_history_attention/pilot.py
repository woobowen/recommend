"""Bounded first-stage Instruments training and exact checkpoint continuation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from lc_rec.beauty_history_attention.final_preflight import physical_gpu
from lc_rec.beauty_history_attention.formal import child_train_env
from lc_rec.beauty_history_attention.identity import atomic_json, require
from lc_rec.beauty_history_attention.train import VENDOR

from .settings import DATA, GPU, MODEL, ROOT, SNAPSHOT, TRAIN_CONFIG, preflight_destination


def run(command, env, receipt):
    start = time.monotonic()
    atomic_json(receipt, {"argv": command, "status": "RUNNING", "cwd": os.getcwd()})
    result = subprocess.run(command, env=env, check=False, stdin=subprocess.DEVNULL)
    atomic_json(receipt, {"argv": command, "exit_code": result.returncode, "cwd": os.getcwd(),
                          "seconds": time.monotonic() - start})
    result.check_returncode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not sys.flags.optimize and SNAPSHOT.name == args.commit, "fixed deployment required")
    preflight_destination(args.output)
    output = args.output.resolve()
    require(output.parent == ROOT and os.environ.get("CUDA_VISIBLE_DEVICES") == GPU,
            "require the isolated pilot namespace and the verified physical GPU")
    output.mkdir(exist_ok=False)
    training = output / "training"
    command = [sys.executable, "-B", "-m", "lc_rec.instruments_history_attention.train",
               "--source-root", str(VENDOR), "--data-root", str(DATA), "--model", str(MODEL),
               "--output", str(training), "--config", str(TRAIN_CONFIG), "--run-commit", args.commit,
               "--boundary-preflight"]
    with physical_gpu() as resources:
        atomic_json(output / "resources-start.json", resources)
        run([*command, "--stop-after-epoch", "1"], child_train_env(), output / "train-stop.json")
        run([*command, "--resume", str(training / "checkpoint-2")], child_train_env(), output / "train-resume.json")


if __name__ == "__main__":
    main()
