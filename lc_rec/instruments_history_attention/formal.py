"""Prepare, authorize, recover and observe the isolated Instruments B series."""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from lc_rec.beauty_history_attention import evaluate as shared_eval
from lc_rec.beauty_history_attention.formal import (
    RUNNER_DEPLOYMENT_SHA, RUNNER_JOBS, archive_partial, child_train_env, clean_terminal,
    install_immutable, lock, read_record, resources, set_phase, source_files,
)
from lc_rec.beauty_history_attention.identity import (
    ADAPTER_MEMBERS, IDENTITY_FILE, atomic_json, require, sha, verify_adapter_identity, verify_assets,
    verify_base_model,
)
from lc_rec.beauty_history_attention.train import VENDOR, load_config, verify_checkpoint
from lc_rec.shuffle_v2 import beauty

from . import evaluate, settings as s

PACKAGE = "lc_rec.instruments_history_attention"
RUNNER = RUNNER_JOBS.parent / "scripts/runner-a1-96h-1fefc09a15c1cb73.py"
RUNNER_SHA = "1fefc09a15c1cb73878417f9eb50d0fe9e8fa1b2f60cc70b27f7cc4ed9cb0947"
RUNNER_DEPLOYMENT = RUNNER.with_name(RUNNER.name + ".deployment.json")
OUTPUT = s.ROOT / "formal-b-letter-instruments-20261201"
BUDGETS = {
    "training_seconds": 32 * 3600,
    "generation_seconds": 28 * 3600,
    "metrics_seconds": 3 * 3600,
    "chain_seconds": 66 * 3600,
    "monitor_seconds": 15 * 60,
    "minimum_start_free_bytes": 72 * 1024**3,
    "minimum_resume_free_bytes": 24 * 1024**3,
}


def plan_fields(commit):
    require(re.fullmatch(r"[a-f0-9]{40}", commit) and s.SNAPSHOT == s.ROOT / "releases" / commit,
            "use the fixed Instruments commit-named deployment")
    require(load_config(s.TRAIN_CONFIG, s.PROFILE)["mode"] == "bidirectional", "formal B training config")
    return {
        "schema": 1, "experiment_id": s.PROFILE.experiment_id, "run_commit": commit,
        "output_root": str(OUTPUT), "gpu_uuid": s.GPU, "backend": "eager", "mode": "bidirectional",
        "train_config": str(s.TRAIN_CONFIG), "config_sha256": sha(s.TRAIN_CONFIG),
        "evaluation_config": str(s.EVAL_CONFIG), "evaluation_config_sha256": sha(s.EVAL_CONFIG),
        "snapshot_manifest_sha256": sha(s.SNAPSHOT / "SOURCE.sha256"),
        "historical_training_commit": s.A_COMMIT, "historical_v2_commit": s.V2_COMMIT,
        "data_root": str(s.DATA), "data_sha256": s.PROFILE.assets,
        "model": str(s.MODEL), "model_revision": s.MODEL.name,
        "replay_dir": str(s.REPLAY), "replay_sha256": s.REPLAY_SHA,
        "epoch_steps": list(s.EPOCH_STEPS), "test_users": s.USERS,
        "conditions": list(shared_eval.CONDITIONS), "budgets": BUDGETS,
        "historical_a_results": str(s.HISTORY_RESULTS),
        "historical_a_export": str(s.HISTORY_EXPORT),
    }


def runtime_files(plan):
    files = source_files(s.SNAPSHOT, plan["snapshot_manifest_sha256"])
    names = ("formal.py", "train.py", "settings.py", "evaluate.py", "evaluation.json",
             "config_bidirectional.json", "compare.py")
    require({f"lc_rec/instruments_history_attention/{name}" for name in names} <= files.keys(),
            "Instruments runtime absent from source manifest")
    deployed = {p.relative_to(s.SNAPSHOT).as_posix() for p in (s.SNAPSHOT / "lc_rec").rglob("*")
                if p.is_file() or p.is_symlink()}
    require(deployed == files.keys(), "deployment includes files outside the frozen source manifest")
    return files


def checked_plan(path, digest):
    plan, actual = read_record(path, digest)
    require(plan == plan_fields(plan["run_commit"]), "formal plan does not match the fixed Instruments deployment")
    return plan, actual


def approval(args):
    require(not sys.flags.optimize and args.plan and args.plan_sha256
            and args.formal_authorization and args.formal_authorization_sha256,
            "formal Instruments requires a pinned plan, actual web review and separate user authorization")
    plan, digest = checked_plan(Path(args.plan), args.plan_sha256)
    auth, auth_digest = read_record(Path(args.formal_authorization), args.formal_authorization_sha256)
    require(auth["experiment_id"] == plan["experiment_id"] and auth["run_commit"] == plan["run_commit"]
            and auth["plan_sha256"] == digest and auth["formal_run_authorized"] is True
            and isinstance(auth["user_authorization_reference"], str) and bool(auth["user_authorization_reference"].strip()),
            "authorization does not cover this Instruments B plan")
    web_path = Path(auth["web_review_path"])
    web, web_digest = read_record(web_path, auth["web_review_sha256"])
    require(web["experiment_id"] == plan["experiment_id"] and web["run_commit"] == plan["run_commit"]
            and web["plan_sha256"] == digest and web["web_second_review"] == "PASS"
            and isinstance(web["review_reference"], str) and bool(web["review_reference"].strip()),
            "web review does not pass this Instruments B plan")
    return plan, digest, auth_digest, web_path, web_digest


def job_id(attempt):
    require(type(attempt) is int and 1 <= attempt <= 99, "invalid formal attempt")
    return f"letter-instruments-history-b-formal-20261201-r{attempt}"


def runner(*args):
    require(sha(RUNNER) == RUNNER_SHA and sha(RUNNER_DEPLOYMENT) == RUNNER_DEPLOYMENT_SHA,
            "existing detached runner deployment changed")
    command = ["/usr/bin/python3", "-I", "-S", "-B", str(RUNNER), *map(str, args)]
    return json.loads(subprocess.check_output(command, text=True))


def query(attempt):
    root = RUNNER_JOBS / job_id(attempt)
    return runner("query", root) if root.exists() else None


def request_args(args):
    return ["--plan", str(args.plan), "--plan-sha256", args.plan_sha256,
            "--formal-authorization", str(args.formal_authorization),
            "--formal-authorization-sha256", args.formal_authorization_sha256]


def verify_child(args, commit, mode):
    # Each child is bound to the verified runner's immutable request. Children
    # use args.plan + auth hashes derived from that request, with no new authority.
    own = os.environ.get("GRID_JOB_ID", "")
    require(own.startswith("letter-instruments-history-b-formal-20261201-r"), "formal Instruments is runner-only")
    attempt = int(own.rsplit("-r", 1)[1])
    require(own == job_id(attempt) and os.environ.get("GRID_JOB_DIR") == str(RUNNER_JOBS / own),
            "foreign Instruments runner")
    job = RUNNER_JOBS / own
    request, _ = read_record(job / "request.json")
    accepted, _ = read_record(job / "accepted.json")
    status, _ = read_record(job / "status.json")
    canonical = json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    require(accepted["runner_sha256"] == RUNNER_SHA and accepted["runner_path"] == str(RUNNER)
            and accepted["request_sha256"] == hashlib.sha256(canonical).hexdigest()
            and request["job_id"] == status["job_id"] == own and status["status"] == "RUNNING",
            "formal child lacks the exact accepted active runner request")
    values = request["argv"]
    received = args.formal_plan if hasattr(args, "formal_plan") else args.plan
    args.plan = Path(received)
    args.plan_sha256 = values[values.index("--plan-sha256") + 1]
    plan, _, auth_digest, _, _ = approval(args)
    require(values == [str(s.PYTHON), "-B", "-m", PACKAGE + ".formal", "worker",
                       "--attempt", str(attempt), *request_args(args)]
            and request["capture_version"] == commit == plan["run_commit"]
            and mode == plan["mode"] and (getattr(args, "attempt", None) in (None, attempt)),
            "formal child differs from immutable request")
    require(read_record(OUTPUT / "launch.json")[0] == {
        "plan_sha256": args.plan_sha256, "authorization_sha256": auth_digest,
    }, "formal output belongs to another launch")
    return plan


def verify_training_launch(args, mode):
    plan = verify_child(args, args.run_commit, mode)
    attempt = int(os.environ["GRID_JOB_ID"].rsplit("-r", 1)[1])
    attempt_dir = OUTPUT / f"attempt-r{attempt}"
    choice, _ = read_record(attempt_dir / "training.json")
    launch_record, _ = read_record(attempt_dir / "train-execution.json")
    require(launch_record["argv"] == [str(s.PYTHON), "-B", "-m", PACKAGE + ".train", *sys.argv[1:]]
            and args.output == choice["path"] and args.resume == choice["resume_from"]
            and args.config == plan["train_config"] and args.data_root == str(s.DATA)
            and args.model == str(s.MODEL) and os.environ.get("CUDA_VISIBLE_DEVICES") == s.GPU,
            "formal training command differs from the authorized inputs and recovery point")
    return {"plan_sha256": args.plan_sha256, "authorization_sha256": args.formal_authorization_sha256}


def refresh(attempt):
    result = resources(s.GPU)
    minimum = "minimum_start_free_bytes" if attempt == 1 else "minimum_resume_free_bytes"
    require(not result["compute"] and int(result["gpu"][4]) < 100, "physical GPU is occupied")
    require(result["disk_free_bytes"] >= BUDGETS[minimum], "insufficient disk space")
    return result


def previous_attempts(args, plan_digest, auth_digest):
    elapsed = 0
    for number in range(1, args.attempt):
        old = query(number)
        require(clean_terminal(old) and old["status"] != "SUCCEEDED", "previous attempt has no clean failure")
        request, _ = read_record(RUNNER_JOBS / job_id(number) / "request.json")
        values = request["argv"]
        require(values[values.index("--plan-sha256") + 1] == plan_digest
                and values[values.index("--formal-authorization-sha256") + 1] == auth_digest,
                "attempt belongs to a different launch")
        duration = datetime.fromisoformat(old["ended_at"]) - datetime.fromisoformat(old.get("started_at") or old["received_at"])
        require(duration.total_seconds() >= 0, "invalid previous attempt clock")
        elapsed += duration.total_seconds()
    remaining = BUDGETS["chain_seconds"] - math.ceil(elapsed)
    require(remaining > 0, "cumulative formal time cap exhausted")
    return remaining


def verify_inputs():
    from . import compare

    verify_assets(s.DATA, s.PROFILE)
    verify_base_model(s.MODEL)
    config = evaluate.load_config(argparse.Namespace(config=s.EVAL_CONFIG))
    evaluate.read_replay(s.REPLAY, config)
    baseline = config["baseline"]
    dependencies = [baseline["entry"], *[config[key] for key in (
        "normal_evaluation_config", "frozen_metrics", "official_cce")],
        str(Path(baseline["normal_test_dir"]) / "rank0.json")]
    expected = {row["path"]: row["sha256"] for row in config["files"]}
    for value in [*dependencies, *[row["path"] for row in baseline["author_sources"].values()]]:
        require(sha(value) == expected[value], f"historical evaluation dependency changed: {value}")
    compare.historical_table(s.HISTORY_RESULTS)
    manifest, _ = read_record(s.HISTORY_RESULTS / "review-export-manifest.json")
    for name, claim in manifest["array_files"].items():
        require(Path(name).name == name, "historical export array name")
        compare.checked_file(s.HISTORY_EXPORT / name, claim)
    compare.checked_file(s.HISTORY_EXPORT / "beam_dictionary.json", manifest["beam_dictionary"])


def submit(args):
    plan, plan_sha, auth_sha, web, web_sha = approval(args)
    identity = {"plan_sha256": plan_sha, "authorization_sha256": auth_sha}
    files = runtime_files(plan)
    with lock(s.ROOT / "formal-submission.lock"):
        prior = query(args.attempt)
        if prior:
            recorded, _ = read_record(RUNNER_JOBS / job_id(args.attempt) / "request.json")
            require(recorded["argv"][-8:] == request_args(args), "duplicate attempt has a different immutable request")
            return prior
        require(not (OUTPUT / "complete.json").exists(), "the full series has already completed")
        timeout = previous_attempts(args, plan_sha, auth_sha)
        refresh(args.attempt)
        verify_inputs()
        OUTPUT.mkdir(exist_ok=True)
        install_immutable(OUTPUT / "launch.json", identity)
        inputs = [(s.SNAPSHOT / path, digest) for path, digest in files.items()] + [
            (s.SNAPSHOT / "SOURCE.sha256", plan["snapshot_manifest_sha256"]),
            (args.plan, plan_sha), (args.formal_authorization, auth_sha), (web, web_sha),
        ]
        request = {
            "schema": 1, "host": "zwlab-01", "uid": 1005, "user": "bwwu", "namespace": "sid-extensions-p0/new-server",
            "deployment_sha256": RUNNER_DEPLOYMENT_SHA, "capture_version": plan["run_commit"],
            "job_id": job_id(args.attempt), "cwd": str(s.SNAPSHOT), "timeout_seconds": timeout,
            "argv": [str(s.PYTHON), "-B", "-m", PACKAGE + ".formal", "worker",
                     "--attempt", str(args.attempt), *request_args(args)],
            "env": s.ENV | {"CUDA_VISIBLE_DEVICES": s.GPU},
            "inputs": [{"path": str(path), "sha256": digest} for path, digest in inputs],
        }
        request_file = s.ROOT / "inputs" / f"{job_id(args.attempt)}.json"
        install_immutable(request_file, request)
        return runner("submit", RUNNER_JOBS, request_file)


def checkpoint(path, plan):
    match = re.fullmatch(r"checkpoint-(\d+)", path.name)
    require(match and int(match[1]) in s.EPOCH_STEPS and path.resolve() == path, "invalid formal checkpoint path")
    identity = verify_checkpoint(path, plan["run_commit"], plan["config_sha256"], plan["mode"], s.PROFILE)
    require(identity["scope"] == "FORMAL" and identity["global_step"] == int(match[1]), "foreign formal checkpoint")
    return identity


def recovery_training(args, plan):
    for earlier in range(args.attempt - 1, 0, -1):
        state = OUTPUT / f"attempt-r{earlier}" / "training.json"
        if state.exists():
            training = Path(read_record(state)[0]["path"])
            require(training.parent == OUTPUT and training.resolve() == training
                    and re.fullmatch(r"training-r[1-9][0-9]?", training.name), "invalid recovery path")
            completed = [p for p in training.glob("checkpoint-*") if (p / "complete.json").exists()]
            if completed:
                latest = max(completed, key=lambda p: int(p.name.removeprefix("checkpoint-")))
                checkpoint(latest, plan)
                return training, latest
    return OUTPUT / f"training-r{args.attempt}", None


def validation_choice(training, plan):
    final = training / f"checkpoint-{s.EPOCH_STEPS[-1]}"
    checkpoint(final, plan)
    state, _ = read_record(final / "trainer_state.json")
    losses = [[row["step"], row["eval_loss"]] for row in state["log_history"] if "eval_loss" in row]
    require([step for step, _ in losses] == list(s.EPOCH_STEPS)
            and all(math.isfinite(loss) for _, loss in losses)
            and (state["global_step"], state["epoch"]) == (s.EPOCH_STEPS[-1], 4.0),
            "four complete validation boundaries are required")
    step, loss = min(losses, key=lambda row: (row[1], row[0]))
    selected = training / f"checkpoint-{step}"
    require((state["best_model_checkpoint"], state["best_metric"]) == (str(selected), loss),
            "checkpoint selection differs from earliest minimum validation loss")
    if selected != final:
        checkpoint(selected, plan)
    return selected, losses


def verify_selected_adapter(plan, path):
    receipt, _ = read_record(OUTPUT / "training-result.json")
    path = Path(path)
    require(path.resolve() == path and path.is_relative_to(OUTPUT) and str(path) == receipt["adapter"]
            and receipt["run_commit"] == plan["run_commit"]
            and receipt["completed_training_step"] == s.EPOCH_STEPS[-1],
            "generation requires the one completed Instruments checkpoint")
    meta = verify_adapter_identity(path, scope="FORMAL", mode="bidirectional", run_commit=plan["run_commit"],
                                   profile=s.PROFILE)
    require(meta["config_sha256"] == plan["config_sha256"] == receipt["config_sha256"]
            and sha(path / IDENTITY_FILE) == receipt["adapter_manifest_sha256"]
            and meta["adapter_sha256"] == receipt["adapter_sha256"]
            and meta["checkpoint_source"]["path"] == receipt["best_checkpoint"]
            and meta["checkpoint_source"]["complete_sha256"] == receipt["checkpoint_manifest_sha256"],
            "training handoff and selected adapter differ")
    return meta


def launch(module, arguments, env, timeout, receipt):
    argv = [str(s.PYTHON), "-B", "-m", PACKAGE + "." + module, *map(str, arguments)]
    install_immutable(receipt, {"argv": argv, "timeout_seconds": timeout,
                                "env": {k: env[k] for k in (s.ENV | {"CUDA_VISIBLE_DEVICES": ""})}})
    subprocess.run(argv, env=env, stdin=subprocess.DEVNULL, timeout=timeout, check=True)


def finish_training(plan, args, attempt):
    handoff = OUTPUT / "training-result.json"
    if handoff.exists():
        path = Path(read_record(handoff)[0]["adapter"])
        verify_selected_adapter(plan, path)
        return path
    training, resume = recovery_training(args, plan)
    install_immutable(attempt / "training.json", {
        "path": str(training), "resume_from": str(resume) if resume else None,
    })
    if not resume or resume.name != f"checkpoint-{s.EPOCH_STEPS[-1]}":
        if resume:
            archive_partial(training, attempt)
        set_phase(attempt, "training", resume=str(resume) if resume else None)
        command = ["--source-root", VENDOR, "--data-root", s.DATA, "--model", s.MODEL, "--output", training,
                   "--config", s.TRAIN_CONFIG, "--run-commit", plan["run_commit"], "--formal-plan", args.plan,
                   "--formal-authorization", args.formal_authorization,
                   "--formal-authorization-sha256", args.formal_authorization_sha256]
        if resume:
            command += ["--resume", resume]
        launch("train", command, child_train_env(), BUDGETS["training_seconds"], attempt / "train-execution.json")
    selected, losses = validation_choice(training, plan)
    rank = read_record(training / "rank0.json")[0]
    if rank["status"] == "TRAINING_COMPLETE":
        native, _ = read_record(training / "best_selection.json")
        require(native["checkpoint"] == str(selected) and native["export_matches_selected_checkpoint_tensors"]
                and native["completed_training_step"] == s.EPOCH_STEPS[-1],
                "native selected adapter lacks verified checkpoint equality")
        path = training / "best_adapter"
    else:
        # Training already completed all updates. Preserve the checkpoint and
        # export its adapter bytes; eager generation strictly reloads every tensor.
        path = attempt / "recovered-best-adapter"
        path.mkdir()
        for name in ADAPTER_MEMBERS:
            shutil.copyfile(selected / name, path / name)
        manifest, _ = read_record(selected / IDENTITY_FILE)
        manifest["checkpoint_source"] = {"path": str(selected), "complete_sha256": sha(selected / "complete.json"),
                                         "global_step": int(selected.name.removeprefix("checkpoint-"))}
        install_immutable(path / IDENTITY_FILE, manifest)
    meta = verify_adapter_identity(path, scope="FORMAL", mode=plan["mode"], run_commit=plan["run_commit"],
                                   profile=s.PROFILE)
    install_immutable(handoff, {
        "adapter": str(path), "adapter_sha256": meta["adapter_sha256"],
        "adapter_manifest_sha256": sha(path / IDENTITY_FILE), "run_commit": plan["run_commit"],
        "config_sha256": plan["config_sha256"], "best_checkpoint": str(selected),
        "checkpoint_manifest_sha256": sha(selected / "complete.json"), "validation_losses": losses,
        "completed_training_step": s.EPOCH_STEPS[-1],
    })
    verify_selected_adapter(plan, path)
    return path


def worker(args):
    plan, _, _, _, _ = approval(args)
    args.mode = plan["mode"]
    verify_child(args, plan["run_commit"], plan["mode"])
    runtime_files(plan)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == s.GPU, "runner GPU mapping mismatch")
    require(not (OUTPUT / "complete.json").exists(), "series already completed")
    attempt = OUTPUT / f"attempt-r{args.attempt}"
    attempt.mkdir(exist_ok=False)
    generation = OUTPUT / "generation"
    with lock(OUTPUT / ".execution.lock"):
        with lock(s.GPU_LOCK):
            atomic_json(attempt / "resources-start.json", refresh(args.attempt))
            path = finish_training(plan, args, attempt)
            set_phase(attempt, "generation")
            launch("formal", ["generate", "--attempt", args.attempt, *request_args(args)],
                   os.environ.copy(), BUDGETS["generation_seconds"], attempt / "generation-execution.json")
            shared_eval.verify_completed_generation(generation, plan["run_commit"], path, "eager")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        set_phase(attempt, "metrics")
        # On retry reuse an already completed, fully verified metric output.
        metric_roots = [OUTPUT / f"attempt-r{i}" / "metrics" for i in range(1, args.attempt)]
        reusable = [p for p in metric_roots if (p / "completion.json").is_file()]
        metrics = reusable[-1] if reusable else attempt / "metrics"
        if not reusable:
            launch("formal", ["score", "--attempt", args.attempt, *request_args(args)],
                   os.environ.copy(), BUDGETS["metrics_seconds"], attempt / "metrics-execution.json")
        shared_eval.verify_completed_metrics(metrics, generation, plan["run_commit"])
        set_phase(attempt, "comparison")
        comparison = OUTPUT / "comparison"
        command = ["--generation", generation, "--metrics", metrics, "--replay-dir", s.REPLAY,
                   "--data-root", s.DATA / "Instruments", "--historical-export", s.HISTORY_EXPORT,
                   "--run-commit", plan["run_commit"], "--purpose", "formal", "--output", comparison]
        launch("compare", command, os.environ.copy(), BUDGETS["metrics_seconds"], attempt / "comparison-execution.json")
        require(read_record(comparison / "summary.json")[0]["users_per_condition"] == s.USERS,
                "incomplete Instruments comparison")
        install_immutable(OUTPUT / "complete.json", {
            "status": "SUCCEEDED", "job_id": job_id(args.attempt), "run_commit": plan["run_commit"],
            "plan_sha256": args.plan_sha256, "training_result_sha256": sha(OUTPUT / "training-result.json"),
            "generation_completion_sha256": sha(generation / "final/completion.json"),
            "metrics": str(metrics), "metrics_completion_sha256": sha(metrics / "completion.json"),
            "comparison_completion_sha256": sha(comparison / "completion.json"),
        })
        set_phase(attempt, "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("plan")
    prep.add_argument("--commit", required=True)
    prep.add_argument("--output", type=Path, required=True)
    obs = commands.add_parser("observe")
    obs.add_argument("--attempt", type=int, required=True)
    for action in ("gate", "submit", "worker", "generate", "score"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--attempt", type=int, required=True)
        cmd.add_argument("--plan", type=Path)
        cmd.add_argument("--plan-sha256")
        cmd.add_argument("--formal-authorization", type=Path)
        cmd.add_argument("--formal-authorization-sha256")
    args = parser.parse_args()
    require(not sys.flags.optimize, "formal operation needs runtime checks")
    if args.action == "plan":
        plan = plan_fields(args.commit)
        runtime_files(plan)
        verify_inputs()
        install_immutable(args.output, plan)
        result = {"plan": str(args.output), "sha256": sha(args.output), "authorized": False}
    elif args.action == "observe":
        phase = OUTPUT / f"attempt-r{args.attempt}" / "stage.json"
        result = {"runner": query(args.attempt), "job_id": job_id(args.attempt),
                  "phase": read_record(phase)[0] if phase.exists() else None, "resources": resources(s.GPU)}
    elif args.action == "gate":
        plan, digest, _, _, _ = approval(args)
        runtime_files(plan)
        result = {"status": "AUTHORIZATION_BOUND", "plan_sha256": digest, "resources": refresh(args.attempt)}
    elif args.action == "submit":
        result = submit(args)
    elif args.action == "generate":
        plan, _, _, _, _ = approval(args)
        verify_child(args, plan["run_commit"], plan["mode"])
        receipt, _ = read_record(OUTPUT / "training-result.json")
        evaluate.run("generate", purpose="formal", adapter=Path(receipt["adapter"]),
                     output=OUTPUT / "generation", run_commit=plan["run_commit"],
                     max_seconds=BUDGETS["generation_seconds"], plan=args.plan, attempt=args.attempt,
                     formal_authorization=args.formal_authorization,
                     formal_authorization_sha256=args.formal_authorization_sha256)
        return
    elif args.action == "score":
        plan, _, _, _, _ = approval(args)
        verify_child(args, plan["run_commit"], plan["mode"])
        evaluate.run("metrics", purpose="formal", predictions=OUTPUT / "generation",
                     output=OUTPUT / f"attempt-r{args.attempt}" / "metrics", evaluation_commit=plan["run_commit"],
                     plan=args.plan, attempt=args.attempt, formal_authorization=args.formal_authorization,
                     formal_authorization_sha256=args.formal_authorization_sha256)
        return
    else:
        worker(args)
        return
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
