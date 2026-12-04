"""Run one accepted formal stage and leave recoverable, verified products."""

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from lc_rec.beauty_history_attention.formal import GPU_IDS, RUNNER_JOBS, SERVER_ROOT as BEAUTY_ROOT, resources
from lc_rec.beauty_history_attention.identity import require, sha, verify_assets, verify_base_model
from lc_rec.beauty_history_attention.prediction_store import (
    CONDITIONS, SPEC, atomically_write_json, read_json, verify_final,
)

from .formal_budget import CPU_PRODUCTS, PHASE_SECONDS, RUNNER_CLEANUP_SECONDS, job_id, limits_at, request_digest
from .formal_gate import formal_gate
from .train_config import config_at

PACKAGE = "lc_rec.beauty_llama_ed"
HERE = Path(__file__).resolve().parent
CPU_FILES = {
    "metrics": {"summary.json", "arrays.npz", "metrics.csv", "per_user.csv"},
    "comparison": {"summary.json", "draws.npz", "metrics.csv", "main_item_table.csv", "effects.csv"},
}


def verify_stage(path):
    receipt = read_json(path / "completion.json")
    expected = CPU_FILES[path.name]
    require(path.resolve() == path and set(receipt["files"]) == expected
            and {p.name for p in path.iterdir()} == expected | {"completion.json"},
            f"wrong completed CPU stage members: {path}")
    require(all((path / file).is_file() and not (path / file).is_symlink()
                and sha(path / file) == record["sha256"] for file, record in receipt["files"].items()),
            f"completed CPU stage changed: {path}")
    return read_json(path / "summary.json")


def verify_formal_selection(output, config_path, commit):
    """Check the four Normal validation results and the selected durable state."""
    config = config_at(config_path)
    training = output / "training"
    state = read_json(training / "complete.json")
    binding = state["binding"]
    evaluations = state["evaluations"]
    require(state["scope"] == binding["scope"] == "formal" and binding["source_commit"] == commit
            and binding["config_sha"] == sha(config_path)
            and binding["base_config_sha"] == sha(Path(config["base_config"]))
            and binding["assets"] == verify_assets(config["data_root"])
            and re.fullmatch(r"[0-9a-f]{64}", binding["plan_sha"])
            and binding["per_epoch"] == 16428 and binding["validation_limit"] == 44726
            and state["updates"] == 8214 and len(evaluations) == 4,
            "formal selection training/config/data binding is incomplete or drifted")
    for epoch, item in enumerate(evaluations, start=1):
        cursor = epoch * binding["per_epoch"]
        require(item["epoch"] == epoch and item["cursor"] == cursor and item["updates"] == cursor // 8
                and item["pending"] == cursor % 8 and item["raw_rows"] == item["valid_rows"] == 44726
                and item["batches"] == 5591 and item["padded_rows"] == 2 and item["last_true_rows"] == 6
                and math.isfinite(item["loss"]) and
                item["loss"] == item["token_mean_times_genuine_rows"] / 44726,
                f"formal Normal validation coverage or aggregation mismatch at epoch {epoch}")
    best = min(evaluations, key=lambda item: item["loss"])
    require(state["best"] == best and state["selected_file"] == f"selection-epoch-{best['epoch']}.pt",
            "selected epoch does not match the minimum Normal validation loss")
    selected = training / state["selected_file"]
    require(selected.is_file() and selected.resolve() == selected and sha(selected) == state["selected_sha256"],
            "selected formal state payload differs")
    return state


def verify_handoff_assets(config_path):
    from lc_rec.beauty_history_attention.aprime_results import A_METRICS_SHA, REPLAY_HASHES
    from lc_rec.beauty_history_attention.evaluate import REPLAY_DIR
    from .comparisons import A_ARRAY_NAMES, A_VALUES, APRIME_B, APRIME_B_SHA, HISTORY
    from .independent_metrics import FROZEN_EVALUATOR, FROZEN_EVALUATOR_SHA, OFFICIAL, OFFICIAL_SHA

    config = config_at(config_path)
    pinned = {
        **{REPLAY_DIR / name: expected for name, expected in REPLAY_HASHES.items()},
        **{A_VALUES / f"cpu-eval-{mode}-r0/primary/per_user_metrics.npz": expected
           for mode, expected in zip(CONDITIONS, A_ARRAY_NAMES, strict=True)},
        HISTORY: A_METRICS_SHA,
        APRIME_B / "arrays.npz": APRIME_B_SHA,
        FROZEN_EVALUATOR: FROZEN_EVALUATOR_SHA,
        OFFICIAL: OFFICIAL_SHA,
    }
    for path, expected in pinned.items():
        require(sha(path) == expected, f"fixed evaluation input drift: {path}")
    return dict(base_model=verify_base_model(config["model"]),
                evaluation={str(path): expected for path, expected in pinned.items()})


@contextmanager
def gpu_lock():
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    lock_path = BEAUTY_ROOT / f"gpu-{GPU_IDS[uuid]}.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        card = resources(uuid)
        require(not card["compute"] and int(card["gpu"][4]) < 100, "GPU is no longer free")
        yield


class PhaseExit(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = 128 - code if code < 0 else code


def start_phase(module, phase_args, timeout, reserve, folder, *, cpu=False):
    require(timeout > 0, f"remaining {module} budget exhausted")
    args = [sys.executable, "-B", "-m", PACKAGE + "." + module, *map(str, phase_args)]
    env = os.environ.copy()
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    target = folder / (module + ".json")
    tick = time.monotonic()
    deadline = tick + timeout
    rec = dict(argv=args, python=sys.executable, cwd=os.getcwd(), device=env["CUDA_VISIBLE_DEVICES"],
               limit=timeout, utc=time.time(), job_id=env["GRID_JOB_ID"])
    atomically_write_json(target, rec)
    child = None
    try:
        # The accepted runner owns the entire process group, including descendants.
        child = subprocess.Popen(args, env=env)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PhaseExit(124, f"{module} exceeded its remaining active budget")
            if shutil.disk_usage(folder).free < reserve:
                raise PhaseExit(75, f"{module} reached the disk stop threshold")
            try:
                code = child.wait(timeout=min(15, remaining))
            except subprocess.TimeoutExpired:
                continue
            if time.monotonic() >= deadline:
                raise PhaseExit(124, f"{module} did not finish before its active deadline")
            if code:
                raise PhaseExit(code, f"{module} exited {code}")
            break
    except BaseException as error:
        rec.update(error=str(error), phase_exit=getattr(error, "code", 1))
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)
            try:
                child.wait(timeout=min(2, max(0, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        raise
    finally:
        rec.update(exit_code=None if child is None else child.returncode, elapsed=time.monotonic()-tick)
        atomically_write_json(target, rec)


def runner_deadline(args):
    """Use the accepted runner's start timestamp, including worker setup time."""
    identifier = job_id(args.output, args.stage, args.attempt)
    location = RUNNER_JOBS / identifier
    require(os.environ.get("GRID_JOB_ID") == identifier and os.environ.get("GRID_JOB_DIR") == str(location),
            "worker requires its exact accepted runner job")
    spec = read_json(location / "request.json")
    accepted = read_json(location / "status.json")
    acceptance = read_json(location / "accepted.json")
    plan = args.output / "chain/plan.json"
    inputs = {record["path"]: record["sha256"] for record in spec["inputs"]}
    require(acceptance["request_sha256"] == request_digest(spec) and inputs.get(str(plan)) == sha(plan),
            "accepted runner request lacks its immutable chain plan")
    if args.stage == "evaluation":
        selection = args.output / "training/complete.json"
        require(inputs.get(str(selection)) == sha(selection), "evaluation request lacks its immutable selection")
    require(spec["job_id"] == accepted["job_id"] == identifier
            and spec["capture_version"] == args.source_commit and spec["cwd"] == str(HERE.parents[1])
            and spec["env"]["BEAUTY_ED_SCOPE"] == args.scope
            and spec["env"]["CUDA_VISIBLE_DEVICES"] == os.environ["CUDA_VISIBLE_DEVICES"]
            and spec["argv"][:4] == [sys.executable, "-B", "-m", PACKAGE + ".pipeline"]
            and spec["argv"][4:] == sys.argv[1:]
            and spec["timeout_seconds"] == args.budget["timeout_seconds"] and accepted["status"] == "RUNNING",
            "worker differs from the accepted runner request")
    start = datetime.fromisoformat(accepted["started_at"]).timestamp()
    age = time.time() - start
    require(age >= 0, "runner start lies in the future")
    return time.monotonic() + spec["timeout_seconds"] - age - RUNNER_CLEANUP_SECONDS


def pipeline(args):
    require(args.scope == "formal" and os.environ.get("BEAUTY_ED_SCOPE") == "formal"
            and args.config == HERE / "config.json" and args.source_commit == HERE.parents[1].name
            and Path.cwd() == HERE.parents[1], "formal worker requires its exact frozen snapshot and recipe")
    deadline = runner_deadline(args)
    formal_gate(HERE.parents[1], args.source_commit, args.formal_gate, args.formal_gate_sha256,
                output=args.output, gpu=os.environ["CUDA_VISIBLE_DEVICES"], required=True)
    budgets = limits_at(HERE / "formal_limits.json")
    phases = args.budget["phase_seconds"]
    require(0 < args.budget["timeout_seconds"] <= budgets[args.stage + "_job_seconds"]
            and phases.keys() == PHASE_SECONDS[args.stage].keys()
            and all(0 <= phases[name] <= budgets[key] for name, key in PHASE_SECONDS[args.stage].items()),
            "accepted request has invalid formal limits")
    card = resources(os.environ["CUDA_VISIBLE_DEVICES"])
    require(not card["compute"] and int(card["gpu"][4]) < 100, "GPU is no longer free")
    dest = args.output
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

    def run(module, argv, *, reserve_cpu=0, cpu=False):
        remaining = deadline - time.monotonic() - reserve_cpu
        if remaining <= 0 or phases[module] <= 0:
            raise PhaseExit(124, f"insufficient cumulative budget to start {module}")
        with nullcontext() if cpu else gpu_lock():
            remaining = deadline - time.monotonic() - reserve_cpu
            if remaining <= 0:
                raise PhaseExit(124, f"runtime budget expired before {module}")
            start_phase(module, argv, min(phases[module], remaining), reserve, local, cpu=cpu)

    complete = training / "complete.json"
    if not complete.is_file():
        require(args.stage == "train", "no complete formal training stage")
        flags = []
        if (training / "latest.pt").is_file():
            flags.append("--resume")
        elif training.exists():
            training.rename(local / "pre-first-checkpoint-training")
        run("train", [*common, "--output", training, "--attempt", args.attempt, *flags])
    state = verify_formal_selection(dest, args.config, args.source_commit)
    if args.stage == "train":
        if time.monotonic() >= deadline:
            raise PhaseExit(124, "training receipt verification reached the runner deadline")
        return

    published = generation / "final" / "completion.json"
    if not published.is_file():
        cpu_reserve = sum(phases[module] for module, name in CPU_PRODUCTS.items()
                          if not (dest / name / "completion.json").is_file())
        run("generate", [*common, "--training", training, "--output", generation], reserve_cpu=cpu_reserve)
    result = verify_final(generation)
    binding = result["prediction_binding"]
    require(result["status"] == "PASS" and result["scope"] == "formal" and result["assigned_users"] == 22363
            and read_json(generation / SPEC)["assignment"] == list(range(22363))
            and binding["selection"] == state["selected_sha256"] and binding["training"] == state["binding"]
            and binding["commit"] == args.source_commit,
            "formal prediction axis/selection mismatch")

    for module, folder, flags in (
        ("independent_metrics", metrics, ["--predictions", generation]),
        ("comparisons", compare, ["--metrics", metrics]),
    ):
        if not (folder / "completion.json").is_file():
            if folder.exists():
                folder.rename(local / f"incomplete-{folder.name}")
            comparison_reserve = phases["comparisons"] if module == "independent_metrics" and not (
                compare / "completion.json").is_file() else 0
            run(module, [*flags, "--output", folder], reserve_cpu=comparison_reserve, cpu=True)
        summary = verify_stage(folder)
        require(summary["status"] == "PASS", f"CPU stage failed: {module}")
        if module == "independent_metrics":
            require(summary["prediction_binding"] == binding and summary["scope"] == "formal"
                    and summary["users_per_condition"] == 22363 and summary["conditions"] == list(CONDITIONS)
                    and summary["inputs"]["generation_completion"]["sha256"] == sha(published),
                    "metrics refer to a different generation")
        else:
            require(summary["users"] == 22363 and summary["data"]["ED_metric_completion"]["sha256"]
                    == sha(metrics / "completion.json"), "analysis refers to stale metrics")
    if time.monotonic() >= deadline:
        raise PhaseExit(124, "formal evaluation validation reached the runner deadline")
    atomically_write_json(done, dict(status="COMPLETE", train=sha(complete),
                                    generation=sha(published), metrics=sha(metrics / "completion.json"),
                                    comparison=sha(compare / "completion.json"),
                                    source_commit=args.source_commit, job_id=os.environ["GRID_JOB_ID"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--scope", required=True)
    ap.add_argument("--source-commit", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--attempt", type=int, required=True)
    ap.add_argument("--stage", choices=("train", "evaluation"), required=True)
    ap.add_argument("--budget", required=True, type=json.loads)
    ap.add_argument("--formal-gate", type=Path)
    ap.add_argument("--formal-gate-sha256")
    args = ap.parse_args()
    require(args.output.is_dir(), "runner did not establish output root")
    with (args.output / ".pipeline.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            pipeline(args)
        except PhaseExit as error:
            print(str(error), file=sys.stderr)
            raise SystemExit(error.code) from error


if __name__ == "__main__":
    main()
