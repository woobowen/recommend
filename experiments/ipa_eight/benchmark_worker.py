"""Run capacity-only IPA updates or restore and evaluate their checkpoints."""

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
import traceback

import torch

from experiments.experiment_e.runtime import (
    Stages, json_file, require_disk, restore, restore_parameters, save,
)

from .config import METHODS, probe_config, read_json
from .lifecycle.compile_workers import close_compile_workers
from .probe import (
    changed, file_hash, frozen_versions, make_optimizer, receipt, route_module,
    schedule, seed_all, state_copy, train_update,
)


def effective_config(args):
    profile = read_json(args.profile)
    defaults = {"save_checkpoint": True, "gate_timeout_seconds": 1800}
    profile = {**defaults, **profile}
    fields = {"warmup_updates", "max_updates", "evaluation_rows", *defaults}
    if set(profile) != fields:
        raise ValueError(f"unknown or missing benchmark profile fields: {sorted(set(profile) ^ fields)}")
    for key in fields - {"save_checkpoint"}:
        if type(profile[key]) is not int or profile[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(profile["save_checkpoint"]) is not bool:
        raise ValueError("save_checkpoint must be boolean")
    if profile["max_updates"] <= profile["warmup_updates"]:
        raise ValueError("maximum update count must include both warmup and measured steps")
    config = probe_config(args.unit, args.method)
    if config["route"] == "grid" and profile["evaluation_rows"] % 8:
        raise ValueError("choose a whole number of native GRID validation batches")
    config.update(
        mode="ipa-capacity-benchmark", source_commit=args.commit, benchmark_profile=profile,
        benchmark_profile_sha256=file_hash(args.profile), updates=profile["max_updates"],
        validation_rows=profile["evaluation_rows"], evaluation_rows=profile["evaluation_rows"],
        evaluation_conditions=["Normal"], training_condition="Normal",
    )
    return config


def benchmark_schedule(rows, route, config):
    """Match the two checked batches, then draw from fixed disjoint length bands."""
    batches = schedule(rows, route, config)
    reserved = set(batches[0] + batches[1])
    order = [i for i in range(len(rows)) if i not in reserved]
    rng = random.Random(config["seed"])
    rng.shuffle(order)
    order.sort(key=lambda index: route.history_length(rows[index]))
    updates = config["updates"] + 1  # one extra input batch for disk recovery
    batch = config["batch"]
    if len(order) < (updates - 2) * batch:
        raise ValueError("training population is too small for the configured distinct benchmark windows")
    bands = []
    for i in range(batch):
        band = order[i * len(order) // batch:(i + 1) * len(order) // batch]
        if i == batch - 1:
            # Start with the longest remaining real history, then retain the
            # full upper band at the same proportions for all load scenarios.
            longest = band.pop()
            rng.shuffle(band)
            band.insert(0, longest)
        else:
            rng.shuffle(band)
        bands.append(band)
    for offset in range(updates - 2):
        indexes = [band[offset] for band in bands]
        rng.shuffle(indexes)
        batches.append(indexes)
    if len({index for batch_indexes in batches for index in batch_indexes}) != updates * batch:
        raise RuntimeError("benchmark schedule contains repeated windows")
    return batches


def schedule_receipt(rows, route, batches):
    digest = hashlib.sha256()
    for indexes in batches:
        for index in indexes:
            row = rows[index]
            key = route.row_key(row) if hasattr(route, "row_key") else asdict(row)
            digest.update(json.dumps([index, key], sort_keys=True, separators=(",", ":")).encode())
            digest.update(b"\n")
    return {
        "selection": "historical first two length-stratified batches, then disjoint length bands",
        "indices": batches, "training_rows": len(rows),
        "row_identities_sha256": digest.hexdigest(),
        "history_lengths": [[route.history_length(rows[i]) for i in batch] for batch in batches],
    }


def worker_identity(args):
    proc_stat = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    return {
        "job_id": args.job, "unit": args.unit, "method": args.method, "action": args.action,
        "source_commit": args.commit, "host": platform.node(), "pid": os.getpid(),
        "ppid": os.getppid(), "start_ticks": int(proc_stat[19]), "cwd": os.getcwd(),
        "python": sys.executable, "argv": sys.argv, "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "cuda_index": torch.cuda.current_device(), "gpu": torch.cuda.get_device_name(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "torch_num_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "start_unix_ns": time.time_ns(), "start_monotonic_ns": time.monotonic_ns(),
    }


def continuation(args, config, inputs, step):
    return {
        "job_id": args.job, "unit": args.unit, "method": args.method, "source_commit": args.commit,
        "schedule_sha256": inputs["row_identities_sha256"], "windows_consumed": step * config["batch"],
    }


def wait_for_start(args, worker, timeout):
    json_file(args.output / "ready.json", {
        **worker, "ready_monotonic_ns": time.monotonic_ns(), "ready_unix_ns": time.time_ns(),
    })
    if args.gate is None:
        return
    deadline = time.monotonic() + timeout
    while not (args.gate / "start").is_file():
        if time.monotonic() >= deadline or (args.gate / "stop").is_file():
            raise RuntimeError("benchmark worker stopped before the common start gate")
        time.sleep(0.02)


def update(args, route, rows, batches, optimizer, params, generator, config, stages, step, phase):
    stages.update = step
    lr = config["lr"] * min(1.0, step / max(1, config["warmup"]))
    for group in optimizer.param_groups:
        group["lr"] = lr
    train_update(route, rows, batches[step - 1], optimizer, params, generator, config, stages,
                 args.output, measurement={"phase": phase, "pid": os.getpid()})


def checkpoint_receipt(directory, completion):
    complete = read_json(directory / completion)
    checkpoint = complete["checkpoint"]
    if checkpoint is None:
        raise ValueError("the source worker did not save a benchmark checkpoint")
    step = checkpoint["step"]
    path = directory / f"step-{step}.pt"
    if path.resolve() != Path(checkpoint["file"]).resolve() or file_hash(path) != checkpoint["sha256"]:
        raise ValueError("benchmark checkpoint changed or its receipt points outside the source worker")
    return path, checkpoint


def train(args, config, worker, stages):
    resume = args.action == "resume"
    profile = config["benchmark_profile"]
    require_disk(args.output, config["disk_floor_gib"])
    seed_all(config)
    with stages.stage("load_b0_reference_schedule"):
        route = route_module(config).Route(config)
        rows = route.train_rows()
        params = {name: p for name, p in route.model.named_parameters() if p.requires_grad}
        batches = benchmark_schedule(rows, route, config)
        inputs = schedule_receipt(rows, route, batches)
        route.model.train()
        # Match probe training seeds after model/data setup.
        generator = seed_all(config)
        optimizer = make_optimizer(config, params)
        frozen = frozen_versions(route.model)

    if resume:
        with stages.stage("reload_checkpoint"):
            path, previous = checkpoint_receipt(args.output, "training_complete.json")
            cursor = continuation(args, config, inputs, previous["step"])
            step, _ = restore(path, route, params, optimizer, generator, config, cursor, audit=True)
            if step != previous["step"] or not profile["warmup_updates"] < step <= config["updates"]:
                raise RuntimeError("resume checkpoint cursor outside benchmark budget")
            previous_lr = config["lr"] * min(1.0, step / max(1, config["warmup"]))
            if any(group["lr"] != previous_lr for group in optimizer.param_groups):
                raise RuntimeError("resume checkpoint did not restore scheduled optimizer LR")
        json_file(args.output / "resumed.json", {
            "checkpoint": previous, "exact_parameter_optimizer_rng_readback": True,
            "optimizer_lr": previous_lr, "cursor": cursor, "next_indices": batches[step],
        })
        baseline = state_copy(params)
        step += 1
        update(args, route, rows, batches, optimizer, params, generator, config, stages, step, "resume")
    else:
        baseline = state_copy(params)
        json_file(args.output / "identity.json", {**worker, "assets": route.identity, "inputs": inputs})
        warmup = profile["warmup_updates"]
        for step in range(1, warmup + 1):
            update(args, route, rows, batches, optimizer, params, generator, config, stages, step, "warmup")
        wait_for_start(args, worker, profile["gate_timeout_seconds"])
        for target in range(warmup + 1, config["updates"] + 1):
            if args.gate is not None and (args.gate / "stop").is_file():
                break
            step = target
            update(args, route, rows, batches, optimizer, params, generator, config, stages, step, "measure")

    if step <= profile["warmup_updates"]:
        raise RuntimeError("benchmark worker completed no post-warmup update")
    checkpoint = None
    if profile["save_checkpoint"]:
        require_disk(args.output, config["disk_floor_gib"])
        path = args.output / f"step-{step}.pt"
        with stages.stage("save_checkpoint"):
            save(path, route, params, optimizer, generator, step, config, None,
                 continuation(args, config, inputs, step))
            checkpoint = receipt(args.output, path, step)
    del optimizer, generator
    with stages.stage("parameter_reference_audit"):
        changes = changed(params, baseline)
        unchanged = frozen == frozen_versions(route.model)
        if not changes or not unchanged:
            raise RuntimeError("expected trainable update or frozen parameter invariant missing")
        audit = route.audit()
    suffix = "resume" if resume else "train"
    json_file(args.output / f"parameters-{suffix}.json", {
        "changed": changes, "trainable_tensors": len(params), "frozen_tensors": len(frozen),
        "reference": audit, "frozen_tensor_version_counters_unchanged": unchanged,
    })
    completion = "resume_complete.json" if resume else "training_complete.json"
    json_file(args.output / completion, {
        "updates": step, "checkpoint": checkpoint, "ends_monotonic_ns": time.monotonic_ns(),
        "ends_unix_ns": time.time_ns(), "benchmark_only": True,
    })


def evaluate(args, config, stages):
    source = args.checkpoint_from or args.output
    completion = ("resume_complete.json" if (source / "resume_complete.json").is_file()
                  else "training_complete.json")
    module = route_module(config)
    with stages.stage("load_evaluation_checkpoint"):
        path, checkpoint = checkpoint_receipt(source, completion)
        state = torch.load(path, map_location="cpu", weights_only=False)
        cursor = state["continuation"]
        step = state["step"]
        stages.update = step
        identity = read_json(source / "identity.json")
        origin_job, origin_commit = args.checkpoint_origin or (args.job, args.commit)
        expected_cursor = continuation(args, config, identity["inputs"], step)
        expected_cursor.update(job_id=origin_job, source_commit=origin_commit)
        if (identity["job_id"] != origin_job or identity["source_commit"] != origin_commit
                or identity["unit"] != args.unit or identity["method"] != args.method
                or state["config"] != dict(config, source_commit=origin_commit) or state["mode"] != config["mode"]
                or step != checkpoint["step"] or cursor != expected_cursor):
            raise ValueError("evaluation checkpoint provenance differs")
        saved = state["parameters"]
        source_identity = state["identity"]
        if config["route"] == "grid":
            route = module.Route(config)
            route.train_rows()  # reconstruct the strict training asset receipt
            params = {name: p for name, p in route.model.named_parameters() if p.requires_grad}
            restore_parameters(route, params, state, config)
        del state
        gc.collect()
    json_file(args.output / "evaluated_checkpoint.json", checkpoint)
    json_file(args.output / "evaluated_checkpoint_origin.json",
              {"job_id": origin_job, "source_commit": origin_commit, "source": str(source)})

    conditions = config["evaluation_conditions"]
    count = config["evaluation_rows"]
    output = args.output / "evaluation"
    measurement = {"pid": os.getpid()}
    with stages.stage("native_validation"):
        if config["route"] == "llama":
            metrics = module.evaluate_checkpoint(dict(config, checkpoint_identity=source_identity),
                                                 saved, "validation", conditions, count, output,
                                                 measurement=measurement)
            axis = read_json(output / "ipa_validation_axis.json")
        else:
            measurement["start_monotonic_ns"] = time.monotonic_ns()
            metrics = route.evaluate("validation", conditions, count, output)
            torch.cuda.synchronize()
            measurement["end_monotonic_ns"] = time.monotonic_ns()
            with (output / "Normal.jsonl").open() as stream:
                predictions = [json.loads(line) for line in stream]
            axis = {
                "native_batch": 8, "beam": route.model.top_k_for_generation,
                "history_lengths": [len(row["history_items"]) for row in predictions],
                "user_ids": [row["user_id"] for row in predictions],
            }
    if set(metrics) != set(conditions) or not all(metrics.values()) or len(axis["history_lengths"]) != count:
        raise RuntimeError("incomplete benchmark validation output")
    json_file(args.output / "native_validation_window.json", measurement)
    json_file(args.output / "validation_axis.json", axis)
    json_file(args.output / "evaluation.json", metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "resume", "evaluate"))
    parser.add_argument("--unit", required=True)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--job", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--checkpoint-from", type=Path)
    parser.add_argument("--checkpoint-origin", nargs=2, metavar=("JOB", "COMMIT"))
    args = parser.parse_args()
    if args.gate is not None and args.action != "train":
        parser.error("--gate applies only to training")
    if args.checkpoint_from is not None and args.action != "evaluate":
        parser.error("--checkpoint-from applies only to evaluation")
    if args.checkpoint_origin and args.checkpoint_from is None:
        parser.error("--checkpoint-origin requires --checkpoint-from")
    new_output = args.action == "train" or args.checkpoint_from is not None
    if new_output:
        args.output.mkdir(parents=True, exist_ok=True)
    process_file = args.output / f"{args.action}-process.json"
    if process_file.exists() or (new_output and (args.output / "effective.json").exists()):
        raise FileExistsError(f"benchmark worker output already initialized: {args.output}")
    try:
        config = effective_config(args)
        if args.action == "resume":
            if read_json(args.output / "effective.json") != config:
                raise ValueError("resume configuration changed")
        elif new_output:
            json_file(args.output / "effective.json", config)
        worker = worker_identity(args)
        json_file(process_file, worker)
        stages = Stages(args.output)
        if args.action == "evaluate":
            evaluate(args, config, stages)
        else:
            train(args, config, worker, stages)
    except Exception:
        (args.output / f"{args.action}-failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    with close_compile_workers():
        main()
