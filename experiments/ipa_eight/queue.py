"""Sequential, bounded IPA workers under the accepted detached job runner."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.experiment_e.run_job import snapshot

from .config import METHODS, units

DATA = Path("/data/bwwu/ipa-eight-20261209")
LOCKS = Path("/data/bwwu/experiment-e-prep")


def append(path, payload):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(payload, unix=time.time()), allow_nan=False) + "\n")


def run(argv, env, log, gpu, events, stage):
    started = time.monotonic()
    append(events, {"event": "launch", "stage": stage, "argv": argv, "log": str(log)})
    with log.open("x") as stream:
        worker = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                  stderr=subprocess.STDOUT)
        while worker.poll() is None:
            try:
                append(events.with_name("gpu.jsonl"), {**snapshot(gpu), "pid": worker.pid, "stage": stage})
            except (OSError, subprocess.SubprocessError, RuntimeError) as error:
                append(events, {"event": "telemetry_error", "stage": stage, "error": str(error)})
            try:
                worker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
    append(events, {"event": "exit", "stage": stage, "pid": worker.pid, "returncode": worker.returncode,
                    "elapsed_seconds": time.monotonic() - started})
    return worker.returncode


def worker_env(route, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    if route == "grid":
        env.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", TF_CPP_MIN_LOG_LEVEL="2")
    else:
        cuda_home = "/data/bwwu/lc-rec/offload-20261108/cuda-12.4"
        torch_lib = "/data/bwwu/envs/grid-20261009-e61baf3/lib/python3.10/site-packages/torch/lib"
        env.update(CUDA_HOME=cuda_home, LD_LIBRARY_PATH=f"{cuda_home}/lib64:{torch_lib}",
                   DS_ACCELERATOR="cuda", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return env


def queue(args, inventory, output, job, events):
    failed = []
    for name in args.units:
        unit = inventory[name]
        if unit.get("blocked"):
            append(events, {"event": "asset_blocked", "unit": name, "reason": unit["blocked"]})
            failed.append(name)
            continue
        resources = snapshot(args.gpu)
        free = int(next(gpu for gpu in resources["devices"] if gpu["uuid"] == args.gpu)["memory.free"])
        minimum = 23000 if unit["route"] == "llama" else 5000
        if free < minimum:
            append(events, {"event": "gpu_capacity_blocked", "unit": name, "required_MiB": minimum,
                            "snapshot": resources})
            failed.append(name)
            continue
        base = [unit["assets"]["python"], "-B", "-m", "experiments.ipa_eight.probe"]
        common = ["--unit", name, "--job", job, "--commit", args.commit]
        env = worker_env(unit["route"], args.gpu)
        train = run([*base, "train", *common, "--output", str(output / name), "--methods", *args.methods],
                    env, output / f"{name}.train.log", args.gpu, events, f"{name}/train")
        if train:
            failed.append(f"{name}/train")
        if unit["route"] == "llama":
            for method in args.methods:
                out = output / name / method
                if not (out / "training_complete.json").is_file():
                    continue
                result = run([*base, "evaluate", *common, "--method", method, "--output", str(out)],
                             env, output / f"{name}.{method}.evaluate.log", args.gpu, events,
                             f"{name}/{method}/evaluate")
                if result:
                    failed.append(f"{name}/{method}/evaluate")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", nargs="+", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=[*METHODS])
    args = parser.parse_args()
    if len(set(args.units)) != len(args.units) or len(set(args.methods)) != len(args.methods):
        parser.error("duplicate unit or method")
    inventory = units()
    if set(args.units) - set(inventory):
        parser.error("unknown unit")
    job = os.environ["GRID_JOB_ID"]
    output = DATA / "runs" / job
    output.mkdir(parents=True, exist_ok=False)
    symlink = Path(os.environ["GRID_JOB_DIR"]) / "output" / "ipa-run"
    symlink.symlink_to(output, target_is_directory=True)
    events = output / "queue.jsonl"
    with (LOCKS / f"{args.gpu}.lock").open("a") as lease:
        append(events, {"event": "waiting_for_gpu_lease", "gpu": args.gpu, "job_id": job,
                        "units": args.units, "methods": args.methods, "commit": args.commit})
        fcntl.flock(lease, fcntl.LOCK_EX)
        append(events, {"event": "gpu_lease_acquired", "snapshot": snapshot(args.gpu)})
        failed = queue(args, inventory, output, job, events)
    append(events, {"event": "finished", "failed": failed})
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
