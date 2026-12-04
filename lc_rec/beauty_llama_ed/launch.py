"""Submit a fixed source snapshot to the project's accepted independent runner."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import sys

from lc_rec.beauty_history_attention.formal import (
    GPU_IDS, PYTHON, RUNNER, RUNNER_JOBS, check_runner, resources, runner,
)
from lc_rec.beauty_history_attention.identity import require, sha
from lc_rec.beauty_history_attention.prediction_store import atomically_write_json, read_json
from .train_config import config_at
from .formal_gate import formal_gate

PACKAGE = "lc_rec.beauty_llama_ed"
ROOT = Path(__file__).resolve().parents[2]
ENV = dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
           PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4",
           MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", USE_TF="0", USE_FLAX="0",
           CUDA_DEVICE_ORDER="PCI_BUS_ID", TORCHINDUCTOR_COMPILE_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")


def remaining_formal_budget(output, stage, attempt, total):
    seconds = 0.0
    for number in range(1, attempt):
        previous = RUNNER_JOBS / f"letter-beauty-v2-ed-{output.name}-formal-{stage}-r{number}"
        observed = runner("query", previous)
        require(observed.get("supervisor_alive") is False and observed.get("worker_alive") is False
                and observed.get("workgroup_live") is False and observed.get("cleanup_verified") is True
                and observed.get("status") in {"FAILED", "WORKERS_TERMINATED", "TIMED_OUT", "INTERRUPTED",
                                              "SUPERVISOR_ERROR", "SUCCEEDED"}
                and observed.get("started_at") and observed.get("ended_at"),
                "prior attempt lacks a verified terminal process group")
        seconds += (datetime.fromisoformat(observed["ended_at"])
                    - datetime.fromisoformat(observed["started_at"])).total_seconds()
    remaining = total - int(seconds + .999)
    terminal = output / ("training/complete.json" if stage == "train" else "complete.json")
    require(remaining > 0 and not terminal.exists(), "formal stage complete or its wall budget exhausted")
    return remaining


def request(args):
    config_path = ROOT / "lc_rec/beauty_llama_ed/config.json"
    config = config_at(config_path)
    require(re.fullmatch("[0-9a-f]{40}", args.commit) and ROOT.name == args.commit,
            "must run from a commit-named snapshot")
    deployment = check_runner()
    require(args.output.is_absolute() and args.output.parent.is_dir()
            and args.output.parent.name == "beauty-llama-ed-20261203", "invalid isolated output root")
    require(args.gpu in GPU_IDS, "unknown GPU identity")
    manifest = ROOT / "SOURCE.sha256"
    files = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        file = ROOT / name
        require(file.is_relative_to(ROOT) and ".." not in Path(name).parts and file.is_file()
                and not file.is_symlink() and sha(file) == digest, f"snapshot drift: {name}")
        files[str(file)] = digest
    files[str(manifest)] = sha(manifest)
    env = ENV | read_json(Path(config["evaluation_config"]))["gpu_environment"]
    env.update(CUDA_VISIBLE_DEVICES=args.gpu, BEAUTY_ED_SCOPE=args.scope)
    common = ["--config", str(config_path), "--scope", args.scope, "--source-commit", args.commit]
    if args.phase in ("train1", "train2"):
        require(args.scope == "preflight", "bounded train phases restricted to preflight")
        timeout = config["preflight"]["train_first_timeout_seconds" if args.phase == "train1" else
                                      "train_second_timeout_seconds"]
        module = "train"
        opts = [*common, "--output", str(args.output / "training"),
                "--attempt", "1" if args.phase == "train1" else "2",
                "--bounded-interrupt" if args.phase == "train1" else "--resume"]
    elif args.phase in ("generate1", "generate2"):
        require(args.scope == "preflight", "bounded generation phases restricted to preflight")
        require(args.assignment and args.assignment.is_file(), "missing independently fixed preflight assignment")
        files[str(args.assignment)] = sha(args.assignment)
        timeout = config["preflight"]["generation_timeout_seconds_each"]
        module = "generate"
        opts = [*common, "--output", str(args.output / "generation"),
                "--training", str(args.output / "training"), "--assignment", str(args.assignment)]
        if args.phase == "generate1":
            opts += ["--one-chunk"]
    elif args.phase == "diagnose":
        require(args.scope == "preflight" and args.assignment and args.assignment.is_file(),
                "diagnosis requires the fixed bounded assignment")
        files[str(args.assignment)] = sha(args.assignment)
        timeout = 600
        module = "diagnose_beams"
        opts = [*common, "--output", str(args.output / "diagnostic"),
                "--training", str(args.output / "training"), "--assignment", str(args.assignment)]
    else:
        limits = read_json(ROOT / "lc_rec/beauty_llama_ed/formal_limits.json")
        require(args.phase == "formal" and args.scope == "formal" and
                args.stage in ("train", "evaluation") and
                all(limits[k] is not None for k in ("chain_seconds", "minimum_free_bytes")),
                "formal entry has no frozen measured budget")
        total = limits[args.stage + "_job_seconds"]
        require(total <= 96 * 3600, "stage exceeds runner maximum")
        gate_status, gate_inputs = formal_gate(ROOT, args.commit, args.formal_gate,
                                                   args.formal_gate_sha256, required=args.submit)
        files.update(gate_inputs)
        print(json.dumps({"formal_execution_gate": gate_status}), file=sys.stderr)
        timeout = remaining_formal_budget(args.output, args.stage, args.attempt, total)
        module = "pipeline"
        opts = [*common, "--output", str(args.output), "--attempt", str(args.attempt), "--stage", args.stage]
        if args.formal_gate:
            opts += ["--formal-gate", str(args.formal_gate), "--formal-gate-sha256", args.formal_gate_sha256]
    limit = config["preflight"]["minimum_free_bytes"] if args.scope == "preflight" else limits["minimum_free_bytes"]
    require(shutil.disk_usage(args.output.parent).free >= limit, "insufficient disk reserve")
    phase = args.phase + ("-" + args.stage if args.phase == "formal" else "")
    identifier = f"letter-beauty-v2-ed-{args.output.name}-{phase}-r{args.attempt}"
    return dict(schema=1, host=deployment["hostname"], uid=deployment["uid"], user=deployment["user"],
                namespace=deployment["namespace"], deployment_sha256=deployment["deployment_sha256"]
                if "deployment_sha256" in deployment else sha(str(RUNNER) + ".deployment.json"),
                capture_version=args.commit, job_id=identifier, cwd=str(ROOT), env=env, timeout_seconds=timeout,
                argv=[str(PYTHON), "-B", "-m", PACKAGE + "." + module, *opts],
                inputs=[dict(path=path, sha256=digest) for path, digest in files.items()])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("train1", "train2", "generate1", "generate2", "diagnose", "formal"))
    ap.add_argument("--scope", choices=("preflight", "formal"), required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--stage", choices=("train", "evaluation"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--assignment", type=Path)
    ap.add_argument("--formal-gate", type=Path)
    ap.add_argument("--formal-gate-sha256")
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    require(args.attempt >= 1, "attempt must be positive")
    spec = request(args)
    if not args.submit:
        print(json.dumps(spec, indent=2))
        return

    if args.phase == "formal" and args.stage == "evaluation":
        selection = read_json(args.output / "training" / "complete.json")
        require(selection["scope"] == "formal" and selection["binding"]["source_commit"] == args.commit,
                "evaluation needs the original full formal training receipt")
    args.output.mkdir(exist_ok=True)
    path = args.output / (spec["job_id"] + ".json")
    if path.exists():
        require(read_json(path) == spec, "request changed for existing job ID")
    else:
        card = resources(args.gpu)
        require(not card["compute"] and int(card["gpu"][4]) < 100, "selected GPU is occupied")
        atomically_write_json(path, spec)
    print(runner("submit", RUNNER_JOBS, path))


if __name__ == "__main__":
    main()
