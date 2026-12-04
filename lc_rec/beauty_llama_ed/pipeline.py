"""Formal train → select → generate → CPU metrics and historical comparisons."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from lc_rec.beauty_history_attention.formal import resources
from lc_rec.beauty_history_attention.identity import require, sha
from lc_rec.beauty_history_attention.prediction_store import atomically_write_json, read_json, verify_final

from .formal_gate import formal_gate

PACKAGE = "lc_rec.beauty_llama_ed"
HERE = Path(__file__).resolve().parent
GIB = 1024**3


def verify_stage(path):
    receipt = read_json(path / "completion.json")
    require(all(sha(path / file) == record["sha256"] for file, record in receipt["files"].items()),
            f"completed CPU stage changed: {path}")
    return receipt


def start_phase(module, phase_args, timeout, reserve, folder, *, cpu=False):
    args = [sys.executable, "-B", "-m", PACKAGE + "." + module, *map(str, phase_args)]
    env = os.environ.copy()
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    target = folder / (module + ".json")
    tick = time.monotonic()
    rec = dict(argv=args, python=sys.executable, cwd=os.getcwd(), device=env["CUDA_VISIBLE_DEVICES"],
               limit=timeout, utc=time.time())
    atomically_write_json(target, rec)
    # The accepted runner owns our process group, including stage subprocesses.
    child = subprocess.Popen(args, env=env)
    try:
        while child.poll() is None:
            if time.monotonic()-tick >= timeout or shutil.disk_usage(folder).free < reserve:
                raise TimeoutError(f"stage {module} exhausted its resource bound")
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                continue
        rec.update(exit_code=child.returncode, elapsed=time.monotonic()-tick)
        require(child.returncode == 0, f"phase {module} exited {child.returncode}")
    except BaseException as error:
        if child.poll() is None:
            child.send_signal(signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        rec.update(exit_code=child.returncode, elapsed=time.monotonic()-tick, error=repr(error))
        raise
    finally:
        atomically_write_json(target, rec)


def pipeline(args):
    require(args.scope == "formal" and os.environ.get("BEAUTY_ED_SCOPE") == "formal"
            and os.environ.get("GRID_JOB_ID"), "formal worker requires an explicit formal runner request")
    formal_gate(HERE.parents[1], args.source_commit, args.formal_gate,
                args.formal_gate_sha256, required=True)
    budgets = read_json(HERE / "formal_limits.json")
    require(budgets[args.stage + "_job_seconds"] <= 96*3600, "runner hard bound")
    card = resources(os.environ["CUDA_VISIBLE_DEVICES"])
    require(not card["compute"] and int(card["gpu"][4]) < 100, "GPU is no longer free")
    dest = args.output
    dest.mkdir(exist_ok=True)
    done = dest / "complete.json"
    training = dest / "training"
    generation = dest / "generation"
    metrics = dest / "metrics"
    compare = dest / "comparison"
    local = dest / f"pipeline-{args.stage}-attempt-{args.attempt}"
    local.mkdir()
    require(shutil.disk_usage(dest).free >= budgets["minimum_free_bytes"], "formal disk reserve")
    atomically_write_json(local / "initial-resources.json", card)
    common = ["--scope", args.scope, "--source-commit", args.source_commit, "--config", args.config]
    reserve = budgets["stop_below_bytes"]

    def run(module, argv, limit, *, cpu=False):
        start_phase(module, argv, budgets[limit], reserve, local, cpu=cpu)

    complete = training / "complete.json"
    if not complete.exists():
        require(args.stage == "train", "no complete formal training stage")
        flags = []
        if (training / "latest.pt").is_file():
            flags.append("--resume")
        elif training.exists():
            training.rename(local / "pre-first-checkpoint-training")
        run("train", [*common, "--output", training, "--attempt", args.attempt, *flags], "train_seconds")
    state = read_json(complete)
    require(state["scope"] == "formal" and state["binding"]["source_commit"] == args.source_commit
            and state["updates"] == 8214 and len(state["evaluations"]) == 4
            and state["selected_sha256"] == sha(training / state["selected_file"]),
            "formal selection is incomplete or drifted")
    if args.stage == "train":
        return
    run("generate", [*common, "--training", training, "--output", generation], "generation_seconds")
    result = verify_final(generation)
    require(result["assigned_users"] == 22363 and result["prediction_binding"]["selection"] == state["selected_sha256"],
            "formal prediction axis/selection mismatch")
    if not metrics.exists():
        run("independent_metrics", ["--predictions", generation, "--output", metrics], "metrics_seconds", cpu=True)
    verify_stage(metrics)
    require(read_json(metrics / "summary.json")["prediction_binding"] == result["prediction_binding"],
            "metrics refer to a different generation")
    if not compare.exists():
        run("comparisons", ["--metrics", metrics, "--output", compare], "comparison_seconds", cpu=True)
    verify_stage(compare)
    require(read_json(compare / "summary.json")["data"]["ED_metric_completion"]["sha256"]
            == sha(metrics / "completion.json"), "analysis refers to stale metrics")
    atomically_write_json(done, dict(status="COMPLETE", train=sha(complete),
                                    generation=sha(generation / "final" / "completion.json"),
                                    metrics=sha(metrics / "completion.json"),
                                    comparison={p.name: sha(p) for p in sorted(compare.iterdir()) if p.is_file()},
                                    source_commit=args.source_commit, job_id=os.environ["GRID_JOB_ID"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--scope", required=True)
    ap.add_argument("--source-commit", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--attempt", type=int, required=True)
    ap.add_argument("--stage", choices=("train", "evaluation"), required=True)
    ap.add_argument("--formal-gate", type=Path)
    ap.add_argument("--formal-gate-sha256")
    args = ap.parse_args()
    require(args.output.is_dir(), "runner did not establish output root")
    with (args.output / ".pipeline.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pipeline(args)


if __name__ == "__main__":
    main()
