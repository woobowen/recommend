"""Run the bounded A′ training and eager generation in the existing Beauty runner."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

from . import formal
from .identity import json_digest, require, sha, verify_assets, verify_base_model


PREFIX = "letter-beauty-v2-history-attn-aprime-preflight"
WALL_LIMIT = 3600
TRAIN_RANK_FIELDS = (
    "historical_commit", "versions", "data_identity", "base_model_identity",
    "tokenizer_identity", "execution_topology", "execution_profile", "rng_scope",
    "parameter_inventory", "optimizer_parameter_names", "optimizer_parameter_count",
    "optimizer_membership_exact", "trainer_loop_patch_sha256", "checkpoint_storage_adaptation",
)
BATCH_FIELDS = ("input_sha256", "label_sha256", "history_sid_mask_sha256", "history_tokens_per_row", "shape")


def batch_observations(path):
    observations = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["event"] == "batch":
                key = (row["epoch_index"], row["loader_yielded"])
                observed = [row[field] for field in BATCH_FIELDS]
                require(key not in observations or observations[key] == observed,
                        f"non-identical resumed training input observed at {key}")
                observations[key] = observed
    return observations


def verify_training_match(training, *, formal: bool):
    from .formal import B_COMMIT, B_ROOT, read_record

    reference = B_ROOT / "training-r1"
    baseline, b_rank_sha = read_record(reference / "rank0.json")
    current, rank_sha = read_record(training / "rank0.json")
    require(baseline["run_commit"] == B_COMMIT and baseline["status"] == "TRAINING_COMPLETE"
            and baseline["mode"] == "bidirectional", "wrong formal B training report")
    expected_steps = 8214 if formal else 10
    status = "TRAINING_COMPLETE" if formal else "BOUNDARY_PREFLIGHT_COMPLETE"
    require(current["status"] == status and current["mode"] == "causal"
            and current["global_step"] == expected_steps and current["epoch"] == 4,
            "incomplete A′ training")
    for field in TRAIN_RANK_FIELDS:
        require(current[field] == baseline[field], f"A′/B train report differs: {field}")
    before = current["initialization"]
    original = baseline["initialization"]
    require(all(before[key] == original[key] for key in ("starts_from_old_adapter", "base_revision", "seed"))
            and before["starts_from_old_adapter"] is False, "A′ did not start from the matched base")
    if before["checkpoint_resume"] is None:
        require(before["lora_b_zero_before_resume"] and current["initial_global_step"] == 0,
                "A′ fresh initialization was not verified")
    else:
        require(formal and 0 < current["initial_global_step"] < expected_steps,
                "only the same formal training lineage can resume")
    ignored = {"output_dir", "logging_dir", "run_name"}
    if not formal:
        ignored.add("max_steps")
    effective = {key: value for key, value in current["training_arguments"].items() if key not in ignored}
    expected = {key: value for key, value in baseline["training_arguments"].items() if key not in ignored}
    require(effective == expected, "A′/B effective training arguments differ")
    if formal:
        require(current["sample_flow"] == baseline["sample_flow"]
                and current["effective_ds"] == baseline["effective_ds"],
                "A′/B formal sample policy or effective DeepSpeed settings differ")
    require(current["attention"]["cuda_backend"] == "EFFICIENT_ATTENTION only"
            and current["attention"]["qkv_dtypes"] == {
                "torch.bfloat16/torch.bfloat16/torch.bfloat16": current["attention"]["layer_calls"]}
            and current["attention"]["layer_calls"] > 0, "A′ training used an unexpected attention path")
    if not formal:
        proof = current["training_dispatch_trace"]
        require(proof["aten::_scaled_dot_product_efficient_attention"] > 0
                and proof["aten::_scaled_dot_product_efficient_attention_backward"] > 0
                and current["parameter_update_validation"]["status"] == "PASS",
                "the real A′ optimizer or kernel preflight did not pass")
    a_events = batch_observations(training / "events.rank0.jsonl")
    b_events = batch_observations(reference / "events.rank0.jsonl")
    keys = set(b_events) if formal else {(0, n) for n in range(1, 21)}
    require(keys <= a_events.keys() and keys <= b_events.keys()
            and all(a_events[key] == b_events[key] for key in keys), "logged training tensors differ from B")
    aligned = []
    all_rows = []
    for epoch in range(1, 5) if formal else [1]:
        filename = f"epoch{epoch}_rows.json"
        a_epoch, a_sha = read_record(training / filename)
        b_epoch, b_sha = read_record(reference / filename)
        expected_count = 131424 if formal else 160
        a_rows, = a_epoch["ranks"]
        b_rows, = b_epoch["ranks"]
        require(len(a_rows) == expected_count and a_rows == b_rows[:expected_count],
                f"actual serialized row order differs at epoch {epoch}")
        all_rows.extend(a_rows)
        aligned.append({"epoch": epoch, "rows": expected_count, "A_prime_sha256": a_sha, "B_sha256": b_sha,
                        "row_order_sha256": json_digest(a_rows)})
    return {
        "status": "PASS", "scope": "FORMAL" if formal else "BOUNDED_FIRST_EPOCH_PREFIX",
        "run_commit": current["run_commit"], "b_commit": B_COMMIT,
        "training_rank0_sha256": rank_sha, "b_rank0_sha256": b_rank_sha,
        "equal_rank_fields": list(TRAIN_RANK_FIELDS), "train_arguments_ignored": sorted(ignored),
        "directly_matched_logged_microbatches": len(keys), "matched_tensors": list(BATCH_FIELDS),
        "actual_row_stream": aligned,
        "cross_epoch_optimizer_batch_sha256": json_digest([all_rows[i:i+64] for i in range(0, len(all_rows), 64)])
        if formal else None,
        "initialization_evidence": "Same source construction, seed, model and tokenizer. B did not record all step-zero tensor hashes.",
        "max_steps_in_this_run": expected_steps, "attention": current["attention"],
        "train_elapsed_seconds": current["elapsed_seconds"],
        "train_peak_reserved_bytes": current["peak_reserved_bytes"],
    }


def verify_source_match(plan, original):
    a = formal.source_files(formal.SNAPSHOT, plan["snapshot_manifest_sha256"], "causal")
    b_path = Path(original["snapshot"]) / "SOURCE.sha256"
    require(sha(b_path) == original["snapshot_manifest_sha256"], "frozen B source manifest identity")
    b = {name: digest for digest, name in (line.split("  ", 1) for line in b_path.read_text().splitlines())}
    allowed = {f"lc_rec/beauty_history_attention/{name}" for name in (
        "README.md", "formal.py", "train.py", "evaluate.py", "test_formal.py",
        "test_prediction_store.py", "inference_probe.py")}
    changes = {name for name, digest in b.items() if a.get(name) != digest}
    require(changes <= allowed, f"frozen B runtime changed unexpectedly: {sorted(changes - allowed)}")
    return {"b_manifest_sha256": original["snapshot_manifest_sha256"],
            "matching_b_members": len(b) - len(changes), "changed_b_members": sorted(changes),
            "added_members": sorted(a.keys() - b.keys()), "snapshot_manifest_sha256": plan["snapshot_manifest_sha256"]}


def output_for(plan, attempt):
    formal.job_id(plan, attempt)
    return formal.SERVER_ROOT / f"aprime-preflight-{plan['job_name']}-r{attempt}"


def job_for(plan, attempt):
    formal.job_id(plan, attempt)
    return f"{PREFIX}-{plan['job_name']}-r{attempt}"


def submit(args, plan, digest):
    deployment = formal.check_runner()
    files = formal.source_files(formal.SNAPSHOT, plan["snapshot_manifest_sha256"], "causal")
    formal.verify_b_reference(plan)
    argv = [str(formal.PYTHON), "-B", "-m", formal.PACKAGE + ".aprime_preflight", "worker",
            "--plan", str(args.plan), "--attempt", str(args.attempt)]
    # The environment matches formal B, with an independent bounded request.
    config, _ = formal.read_record(plan["evaluation_config"], plan["evaluation_config_sha256"])
    env = dict(config["gpu_environment"], CUDA_VISIBLE_DEVICES=plan["gpu_uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONOPTIMIZE="0", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1", TORCHINDUCTOR_COMPILE_THREADS="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", USE_TF="0", USE_FLAX="0")
    job = job_for(plan, args.attempt)
    request = {
        "schema": 1, "host": deployment["hostname"], "uid": deployment["uid"], "user": deployment["user"],
        "namespace": deployment["namespace"], "deployment_sha256": formal.RUNNER_DEPLOYMENT_SHA,
        "capture_version": plan["run_commit"], "job_id": job, "cwd": str(formal.SNAPSHOT),
        "env": env, "timeout_seconds": WALL_LIMIT, "argv": argv,
        "inputs": [{"path": str(formal.SNAPSHOT / name), "sha256": h} for name, h in files.items()]
        + [{"path": str(path), "sha256": h} for path, h in (
            (formal.SNAPSHOT / "SOURCE.sha256", plan["snapshot_manifest_sha256"]),
            (args.plan, digest), (formal.B_PLAN, formal.B_PLAN_SHA))],
    }
    location = formal.RUNNER_JOBS / job
    if location.exists():
        require(formal.read_record(location / "request.json")[0] == request, "preflight runner identity differs")
        return formal.runner("query", location)
    output = output_for(plan, args.attempt)
    require(not output.exists(), "preflight output exists without its runner job")
    formal.check_idle(plan, True)
    request_path = args.plan.parent / f"{job}.request.json"
    formal.install_immutable(request_path, request)
    return formal.runner("submit", formal.RUNNER_JOBS, request_path)


def worker(args, plan, digest):
    from . import evaluate

    job = job_for(plan, args.attempt)
    location = formal.RUNNER_JOBS / job
    require(os.environ.get("GRID_JOB_ID") == job and os.environ.get("GRID_JOB_DIR") == str(location)
            and os.environ.get("CUDA_VISIBLE_DEVICES") == plan["gpu_uuid"], "the existing runner owns this preflight")
    request, _ = formal.read_record(location / "request.json")
    require(request["cwd"] == str(formal.SNAPSHOT) and request["capture_version"] == plan["run_commit"]
            and request["timeout_seconds"] == WALL_LIMIT
            and {"path": str(args.plan), "sha256": digest} in request["inputs"], "wrong preflight request identity")
    output = output_for(plan, args.attempt)
    output.mkdir()
    original = formal.verify_b_reference(plan)
    source = verify_source_match(plan, original)
    replay = {name: sha(formal.REPLAY / name) for name in evaluate.REPLAY_SHA}
    require(replay == evaluate.REPLAY_SHA, "formal B replay mismatch")
    start = time.monotonic()
    evaluation = plan["evaluation_config"]
    train = output / "training"
    prediction = output / "generation"
    metrics = output / "metrics"
    env = os.environ.copy()
    with formal.lock(formal.SERVER_ROOT / f"gpu-{formal.GPU_IDS[plan['gpu_uuid']]}.lock"):
        resources = formal.check_idle(plan, True)
        formal.launch("train", "training", [
            "--source-root", formal.VENDOR, "--data-root", formal.DATA, "--model", formal.MODEL,
            "--output", train, "--config", plan["train_config"], "--run-commit", plan["run_commit"],
            "--boundary-preflight",
        ], output, formal.child_train_env(), 2400)
        alignment = verify_training_match(train, formal=False)
        adapter = train / "preflight_adapter"
        argv = ["generate", "--adapter", adapter, "--run-commit", plan["run_commit"],
                "--output", prediction, "--config", evaluation, "--replay-dir", formal.REPLAY,
                "--purpose", "preflight", "--mode", "causal", "--backend", "eager",
                "--max-seconds", "720", "--sample-budget", "8", "--chunk-users", "4"]
        formal.launch("evaluate", "generation", argv, output, env, 780)
    formal.launch("evaluate", "metrics", [
        "metrics", "--config", evaluation, "--replay-dir", formal.REPLAY, "--predictions", prediction,
        "--output", metrics, "--evaluation-commit", plan["run_commit"], "--purpose", "preflight",
        "--mode", "causal",
    ], output, env | {"CUDA_VISIBLE_DEVICES": ""}, 240)
    require((metrics / "completion.json").is_file(), "bounded metrics completion missing")
    evidence = [train / "rank0.json", train / "best_selection.json", train / "events.rank0.jsonl",
                prediction / "final/generation.json", metrics / "summary.json", metrics / "completion.json"]
    receipt = {
        "status": "PASS", "mode": "causal", "run_commit": plan["run_commit"], "plan_sha256": digest,
        "job_id": job, "attempt": args.attempt, "wall_seconds": time.monotonic() - start,
        "resources_start": resources, "resources_end": formal.resources(plan["gpu_uuid"]),
        "assets": verify_assets(formal.DATA), "base": verify_base_model(formal.MODEL), "replay": replay,
        "source_comparison": source, "training_alignment": alignment,
        "evidence": {str(path): sha(path) for path in evidence},
    }
    formal.install_immutable(output / "preflight-receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=("submit", "worker"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--attempt", default=1, type=int)
    args = parser.parse_args()
    require(not sys.flags.optimize, "A′ preflight requires assertions")
    plan, digest = formal.validate_plan(args.plan)
    require(plan["mode"] == "causal", "use the A′ plan for this bounded preflight")
    result = {"submit": submit, "worker": worker}[args.command](args, plan, digest)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
