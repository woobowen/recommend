"""Execute one IPA LLaMA train, validation, or test stage in a fresh process."""

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import torch

from experiments.experiment_e.llama_route import evaluate_checkpoint
from experiments.experiment_e.runtime import Stages, require_disk, restore, save

from .config import METHODS, read_json
from .formal_llama import atomic_json, config_digest
from .lifecycle.compile_workers import close_compile_workers
from .probe import file_hash, frozen_versions, make_optimizer, receipt, route_module, seed_all, train_update


def schedule(config, population):
    count = config["updates"] * config["batch"]
    if population < count:
        raise ValueError("Formal training window count exceeds one pass through LETTER train")
    generator = torch.Generator(device="cpu").manual_seed(config["seed"])
    indices = torch.randperm(population, generator=generator, device="cpu")[:count].tolist()
    if len(set(indices)) != count:
        raise ValueError("Repeated window in the formal training permutation")
    return indices


def lr_at_step(config, step):
    return config["lr"] * min(1.0, step / config["warmup"])


def continuation(config, schedule_sha, step):
    return {
        "job_id": config["job_id"], "source_commit": config["source_commit"],
        "route": config["route"], "unit": config["unit"], "method": config["method"],
        "schedule_sha256": schedule_sha, "step": step, "windows_consumed": step * config["batch"],
    }


def checkpoint_path(checkpoint, step):
    path = Path(checkpoint["file"])
    if (not path.is_absolute() or checkpoint["step"] != step
            or path.stat().st_size != checkpoint["bytes"] or file_hash(path) != checkpoint["sha256"]):
        raise ValueError("Stage input differs from the committed checkpoint receipt")
    return path


def workers_progress(output, phase, step, **extra):
    atomic_json(output / "worker_progress.json", {
        "phase": phase, "step": step, "unix": time.time(), "pid": os.getpid(), **extra,
    })


def train(config, request, output):
    end = request["step"]
    start = end - config["validate_every"]
    previous = request["previous"]
    if (not 0 <= start < end <= config["updates"]
            or end % config["validate_every"] or (start == 0) != (previous is None)):
        raise ValueError("Wrong training segment or predecessor")

    workers_progress(output, "loading", start)
    generator = seed_all(config)
    route = route_module(config).Route(config)
    rows = route.train_rows()
    indices = schedule(config, len(rows))
    schedule_sha = hashlib.sha256(json.dumps(indices, separators=(",", ":")).encode()).hexdigest()
    if schedule_sha != config["training_schedule_sha256"]:
        raise ValueError("LETTER formal training permutation differs from the verified seed-42 axis")
    route.model.train()
    params = {name: p for name, p in route.model.named_parameters() if p.requires_grad}
    if len(params) != 450 or sum(p.numel() for p in params.values()) != 289652736:
        raise ValueError("Formal LETTER trainable B0 tensor inventory differs")
    optimizer = make_optimizer(config, params)
    frozen = frozen_versions(route.model)
    best = None
    atomic_json(output / "identity.json", {
        "assets": route.identity, "argv": sys.argv, "interpreter": sys.executable,
        "host": platform.node(), "cwd": os.getcwd(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(), "job_id": config["job_id"],
        "source_commit": config["source_commit"], "method": config["method"], "schedule_indices": indices,
        "schedule_sha256": schedule_sha, "source_rows": len(rows), "seed": config["seed"],
        "diagnostic_mode": "single-backward, full replay-ratio checks, per-update formal health",
    })
    if previous is not None:
        workers_progress(output, "restoring", start)
        checkpoint = checkpoint_path(previous["checkpoint"], start)
        if (previous["metric"] != config["select_metric"]
                or previous["validation_axis_sha256"] != config["validation_axis_sha256"]):
            raise ValueError("Previous selection used a different protocol")
        step, saved_best = restore(checkpoint, route, params, optimizer, generator, config,
                                   continuation(config, schedule_sha, start), audit=True)
        if (step != start or saved_best != previous["previous_best"]
                or any(group["lr"] != lr_at_step(config, start) for group in optimizer.param_groups)):
            raise ValueError("Restored step, optimizer LR, or previous best differs")
        best = previous["best"]
        atomic_json(output / "restored.json", {
            "checkpoint": previous["checkpoint"], "restored_continuation": continuation(config, schedule_sha, start),
            "parameter_optimizer_and_all_rng_exact_readback": True, "lr": lr_at_step(config, start),
            "optimizer_steps": sorted({int(state["step"]) for state in optimizer.state.values()}),
            "next_row_indices": indices[start * config["batch"]:(start + 1) * config["batch"]],
            "best": best,
        })

    stages = Stages(output, enabled=False)
    # Compare all small active LoRA tensors across the first successful
    # optimizer update at each boundary. The exact reference digest is checked
    # after each segment, along with every frozen parameter version counter.
    lora_before = {name: param.detach().cpu() for name, param in params.items() if ".lora_" in name}
    torch.cuda.reset_peak_memory_stats()
    for step in range(start + 1, end + 1):
        require_disk(output, config["disk_floor_gib"])
        workers_progress(output, "training", step - 1, update_in_progress=step,
                         windows_consumed=(step - 1) * config["batch"])
        tick = time.monotonic()
        stages.update = step
        lr = lr_at_step(config, step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        begin = (step - 1) * config["batch"]
        selected = indices[begin:begin + config["batch"]]
        train_update(route, rows, selected, optimizer, params, generator, config, stages,
                     output, measurement={"phase": "formal_train", "pid": os.getpid()})
        workers_progress(output, "training", step, windows_consumed=step * config["batch"],
                         last_update_seconds=time.monotonic() - tick)
        if step == start + 1:
            changed = [name for name, before in lora_before.items()
                       if not torch.equal(params[name].detach().cpu(), before)]
            if (not changed or len(optimizer.state) != len(params)
                    or any(int(state["step"]) != step for state in optimizer.state.values())):
                raise RuntimeError("Optimizer update did not change LoRA tensors or failed to advance step counters")
            atomic_json(output / "first_update_parameter_delta.json", {
                "step": step, "changed_lora_tensors": changed, "compared_lora_tensors": len(lora_before),
                "unchanged_frozen_version_counters": frozen == frozen_versions(route.model),
            })
            del lora_before
    if any(int(state["step"]) != end for state in optimizer.state.values()):
        raise ValueError("Formal optimizer counters do not match the training cursor")
    if frozen != frozen_versions(route.model):
        raise RuntimeError("A frozen LETTER parameter was mutated during training")

    with (output / "updates.jsonl").open(encoding="utf-8") as stream:
        for step, line in zip(range(start + 1, end + 1), stream, strict=True):
            update = json.loads(line)
            begin = (step - 1) * config["batch"]
            if (update["step"] != step or update["windows"] != config["batch"]
                    or update["training_row_indices"] != indices[begin:begin + config["batch"]]):
                raise ValueError("Recorded optimizer updates differ from the committed training cursor")

    workers_progress(output, "saving", end)
    checkpoint = output / "last.pt"
    require_disk(output, config["disk_floor_gib"])
    save(checkpoint, route, params, optimizer, generator, end, config, best,
         continuation(config, schedule_sha, end))
    saved = receipt(output, checkpoint, end)
    del optimizer, generator
    workers_progress(output, "auditing_reference", end)
    # The exact fixed B0 digest and A0 deterministic FA2/prefix witness were
    # verified by this route before launch and are checked after each segment.
    audit = route.audit()
    if audit["reference_calls"] != (end - start) * config["batch"]:
        raise ValueError("Fixed B0 reference call count differs from the training windows")
    atomic_json(output / "route_audit.json", audit)
    workers_progress(output, "committed", end, windows_consumed=end * config["batch"])
    return {"checkpoint": saved, "windows_consumed": end * config["batch"],
            "schedule_sha256": schedule_sha, "reference_audit": audit}


def verify_predictions(path, expected_indexes, summary):
    """Recompute every reported native summary metric from the retained rows."""
    accumulators = {}
    counts = 0
    with path.open(encoding="utf-8") as stream:
        for index, line in zip(expected_indexes, stream, strict=True):
            record = json.loads(line)
            if (record["row_idx"] != index or len(record["candidates"]) != 20
                    or len(record["relevance"]) != 20):
                raise ValueError("Native row/beam output is incomplete or misaligned")
            metrics = record["metrics"]
            if not accumulators:
                accumulators = {name: [] for name in metrics}
            if metrics.keys() != accumulators.keys() or not all(map(math.isfinite, metrics.values())):
                raise ValueError("Native metric output is inconsistent across users")
            for name, value in metrics.items():
                accumulators[name].append(value)
            counts += 1
    if counts != summary["users"] or counts * 20 != summary["candidates"]:
        raise ValueError("Native predictions do not match users or candidate denominators")
    recomputed = {name: math.fsum(values) / counts for name, values in accumulators.items()}
    if any(summary[name] != value for name, value in recomputed.items()):
        raise ValueError("Native summary does not match retained per-user metrics")
    return recomputed


def evaluate(config, request, output):
    step = request["step"]
    validation = request["phase"] == "validation"
    split = "validation" if validation else "test"
    condition = "Normal" if validation else request["condition"]
    if condition not in config["evaluation_conditions"]:
        raise ValueError("Unexpected native evaluation condition")
    saved_checkpoint = request["checkpoint"]
    path = checkpoint_path(saved_checkpoint, step)
    state = torch.load(path, map_location="cpu", weights_only=False)
    cursor = state["continuation"]
    if (state["format"] != 1 or state["mode"] != config["mode"] or state["config"] != config
            or state["step"] != step
            or cursor != continuation(config, config["training_schedule_sha256"], step)):
        raise ValueError("Native beam checkpoint belongs to a different formal run")
    eval_config = dict(config, checkpoint_identity=state["identity"])
    saved = state["parameters"]
    del state
    gc.collect()
    expected_indexes = ([p["row_idx"] for p in config["validation_axis"]] if validation
                        else range(config["test_users"]))
    limit = config["validation_rows"] if validation else config["evaluation_rows"]
    eval_receipt = {
        "split": split, "step": step, "condition": condition, "checkpoint": saved_checkpoint,
        "validation_axis_sha256": config["validation_axis_sha256"] if validation else None,
        "limit": limit, "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    atomic_json(output / "binding.json", eval_receipt)
    workers_progress(output, split, step, condition=condition)
    native_output = output / "native"
    measurement = {}
    results = evaluate_checkpoint(eval_config, saved, split, (condition,), limit, native_output,
                                  measurement=measurement)
    if set(results) != {condition}:
        raise ValueError("Native LETTER evaluation returned an unexpected condition")
    path = native_output / condition / "predictions.jsonl"
    recomputed = verify_predictions(path, expected_indexes, results[condition])
    return {"metrics": results, "predictions": str(path), "recomputed_metrics": recomputed,
            "native_binding": eval_receipt, "measurement": measurement}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effective", required=True, type=Path)
    parser.add_argument("--request", required=True, type=Path)
    args = parser.parse_args()
    config = read_json(args.effective)
    request = read_json(args.request)
    output = args.request.resolve().parent
    phase = request["phase"]
    if (config["method"] not in METHODS or request["job_id"] != config["job_id"]
            or request["config_sha256"] != config_digest(config)
            or phase not in {"train", "validation", "evaluation"}):
        raise ValueError("Stage request differs from its resolved formal experiment")
    if torch.cuda.device_count() != 1 or not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        raise RuntimeError("Formal LLaMA requires exactly one UUID-bound GPU")
    require_disk(output, config["disk_floor_gib"])
    try:
        with close_compile_workers():
            result = train(config, request, output) if phase == "train" else evaluate(config, request, output)
    except Exception as exc:
        kind = "CUDA_OUT_OF_MEMORY" if isinstance(exc, torch.cuda.OutOfMemoryError) else type(exc).__name__
        atomic_json(output / "failure.json", {
            "kind": kind, "reason": str(exc), "traceback": traceback.format_exc(), "request": request,
        })
        raise
    # Commit only after cleanup succeeded, so a compile pool error cannot
    # leave a success receipt for a worker that returned a failure.
    atomic_json(output / "receipt.json", {"request": request, **result})


if __name__ == "__main__":
    main()
