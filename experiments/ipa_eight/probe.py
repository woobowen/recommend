"""Run two real updates per method, crossing a disk-backed resume boundary."""

import argparse
import gc
import hashlib
import importlib
import os
from pathlib import Path
import platform
import random
import sys
import time
import traceback

import numpy as np
import torch

from experiments.experiment_e.runtime import (
    Stages, append_json, json_file, require_disk, restore, restore_parameters, save,
)

from .config import CONDITIONS, probe_config
from .lifecycle.compile_workers import close_compile_workers
from .objective import (
    METHODS, action_indices, candidate_terms, credit, log_distributions, rollout,
)


def route_module(config):
    return importlib.import_module(f"{__package__}.{config['route']}_route")


def seed_all(config):
    seed = config["seed"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    return torch.Generator(device="cuda").manual_seed(config["candidate_seed"])


def schedule(rows, route, config):
    """Pick distinct training windows by length strata and a fixed seed."""
    batch = config["batch"]
    rng = random.Random(config["seed"])
    order = list(range(len(rows)))
    rng.shuffle(order)
    order.sort(key=lambda i: route.history_length(rows[i]))
    if len(order) < 2 * batch:
        raise ValueError("training population is too small for distinct probe inputs")
    partitions = [[], []]
    for slot in range(batch):
        rank = (slot * (len(order) - 2)) // (batch - 1)
        partitions[0].append(order[rank])
        partitions[1].append(order[rank + 1])
    for partition in partitions:
        rng.shuffle(partition)
    if len(set(partitions[0] + partitions[1])) != 2 * batch:
        raise ValueError("probe schedule contains repeated windows")
    return partitions


def make_optimizer(config, params):
    return getattr(torch.optim, config["optimizer"])(
        params.values(), lr=config["lr"], betas=tuple(config["betas"]),
        eps=config["adam_eps"], weight_decay=config["weight_decay"], foreach=False,
    )


def parameter_gradient(loss, parameter):
    gradient, = torch.autograd.grad(loss, parameter, retain_graph=True, allow_unused=True)
    return None if gradient is None else gradient.detach().float()


def gradient_norm(gradient):
    return None if gradient is None else float(gradient.norm())


def train_update(route, rows, indexes, optimizer, params, generator, config, stages, out, measurement=None):
    optimizer.zero_grad(set_to_none=True)
    started_ns = time.monotonic_ns()
    detailed = measurement is None
    if measurement is not None:
        append_json(out / "step_starts.jsonl", {
            **measurement, "step": stages.update, "start_monotonic_ns": started_ns,
            "windows": len(indexes),
        })
    group = config["group"]
    method = METHODS[config["method"]]
    scale = 1.0 / (len(indexes) * group * 4)
    gold_weight = sum(route.gold_weight(rows[i]) for i in indexes)
    small_params = [name for name, param in params.items() if param.numel() < 100_000]
    probe_name = next((name for name in reversed(small_params) if "lora_B" in name),
                      small_params[-1] if small_params else next(iter(params)))
    parameter = params[probe_name]
    actor_sum = kl_sum = gold_sum = max_delta = 0.0
    counts = dict(exact=0, valid=0, duplicates=0, zero_coefficient_groups=0)
    record_rewards = config.get("record_reward_histogram", False)
    reward_counts = {}
    nonzero_coefficients = zero_reward_groups = 0
    diagnostic = {}
    with stages.stage("effective_batch_update"):
        for slot, row_index in enumerate(indexes):
            row = rows[row_index]
            with route.policy(), torch.no_grad():
                candidates, old = rollout(route, row, group, generator, method)
                target = torch.as_tensor(route.target(row), device=candidates.device, dtype=torch.long)
                if candidates.shape != (group, 4) or old.shape != candidates.shape:
                    raise ValueError("rollout did not return four tokens and their per-token scores")
                if not bool(torch.isfinite(old).all()):
                    raise FloatingPointError("nonfinite rollout log-probability")
                rewards, coefficients, valid, exact = credit(candidates, target, route.catalog, method)

            candidate_ids = candidates.tolist()
            counts["exact"] += int(exact.sum())
            counts["valid"] += int(valid.sum())
            counts["duplicates"] += group - len(set(map(tuple, candidate_ids)))
            counts["zero_coefficient_groups"] += int(coefficients.abs().max() < 1e-7)
            if record_rewards:
                # IPA rewards are integer percentages before floating-point rounding.
                bins = (rewards * 100).round().to(torch.int64).tolist()
                for score in bins:
                    reward_counts[score] = reward_counts.get(score, 0) + 1
                zero_reward_groups += int(not any(bins))
                nonzero_coefficients += int((coefficients.abs() >= 1e-7).sum())
            if detailed:
                append_json(out / "candidates.jsonl", {
                    "step": stages.update, "row_index": row_index, "slot": slot,
                    "history_items": route.history_length(row),
                    "source_row": route.row_key(row) if hasattr(route, "row_key") else None,
                    "target": target.tolist(), "candidates": candidate_ids, "old_logp": old.tolist(),
                    "valid": valid.tolist(), "exact": exact.tolist(), "reward": rewards.tolist(),
                    "actor_coefficients": coefficients.tolist(),
                })
            chunks = candidates.split(config["candidate_chunk"])
            row_actor = row_kl = row_delta = 0.0
            actor_probe = kl_probe = None
            with route.policy():
                # A LLaMA reference context switches B0 adapter/head storage.
                # Keep that scope outside every live differentiable graph.
                with torch.no_grad(), route.reference():
                    references = [log_distributions(route.action_logits(row, part)) for part in chunks]
                offset = 0
                for part, reference in zip(chunks, references, strict=True):
                    end = offset + len(part)
                    current = log_distributions(route.action_logits(row, part))
                    actor, kl, ratio = candidate_terms(
                        current, reference, action_indices(part, route.supports),
                        old[offset:end], coefficients[offset:end], config["epsilon"],
                    )
                    combined = (actor + config["beta"] * kl) * scale
                    if not bool(torch.isfinite(combined)):
                        raise FloatingPointError("nonfinite candidate objective")
                    if detailed and slot == 0:
                        gradient = parameter_gradient(actor * scale, parameter)
                        if gradient is not None:
                            actor_probe = gradient if actor_probe is None else actor_probe + gradient
                        gradient = parameter_gradient(kl * (scale * config["beta"]), parameter)
                        if gradient is not None:
                            kl_probe = gradient if kl_probe is None else kl_probe + gradient
                    combined.backward()
                    row_actor += float(actor.detach())
                    row_kl += float(kl.detach())
                    row_delta = max(row_delta, float((ratio - 1).abs().max()))
                    if (config.get("id") == "grid-instruments-decoder-42-qf"
                            and stages.update == 555 and row_index == 124774):
                        json_file(out / "replay-555.json", {
                            "step": stages.update, "row": row_index, "slot": slot,
                            "candidates": candidate_ids, "old_logp": old.tolist(),
                            "ratio": ratio.tolist(), "max_delta": row_delta,
                            "rewards": rewards.tolist(), "coefficients": coefficients.tolist(),
                        })
                    if row_delta > config["replay_ratio_tolerance"]:
                        raise ValueError(f"old/current candidate replay differs by {row_delta} at row {row_index}")
                    offset = end
                    del current, actor, kl, combined
            gold = route.gold(row)
            contribution = gold * (route.gold_weight(row) / gold_weight)
            if not bool(torch.isfinite(contribution)):
                raise FloatingPointError("nonfinite gold NTP")
            if detailed and slot == 0:
                diagnostic = {
                    "scope": "first training window, all candidate chunks, one parameter",
                    "parameter": probe_name, "row_index": row_index,
                    "actor": gradient_norm(actor_probe), "weighted_kl": gradient_norm(kl_probe),
                    "weighted_ntp": gradient_norm(
                        parameter_gradient(contribution * config["lambda_ntp"], parameter)),
                }
            (contribution * config["lambda_ntp"]).backward()
            actor_sum += row_actor * scale
            kl_sum += row_kl * scale
            gold_sum += float(contribution.detach())
            max_delta = max(max_delta, row_delta)
            if detailed:
                append_json(out / "group_losses.jsonl", {
                    "step": stages.update, "row_index": row_index, "slot": slot,
                    "actor": row_actor / (group * 4), "forward_kl": row_kl / (group * 4),
                    "gold_ntp": float(gold.detach()), "max_abs_ratio_delta": row_delta,
                })
            else:
                del gold, contribution

        missing = [name for name, p in params.items() if p.grad is None]
        frozen_grads = [name for name, p in route.model.named_parameters()
                        if not p.requires_grad and p.grad is not None]
        if missing or frozen_grads:
            raise RuntimeError(f"unexpected gradient paths: missing={missing}, frozen={frozen_grads}")
        gradient = torch.nn.utils.clip_grad_norm_(list(params.values()), config["grad_clip"],
                                                  error_if_nonfinite=True, foreach=False)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    ended_ns = time.monotonic_ns()
    update = {
        "step": stages.update, "wall_sec": (ended_ns - started_ns) / 1_000_000_000,
        "groups": len(indexes), "candidates_per_group": group, "candidate_chunk": config["candidate_chunk"],
        "gold_supervised_weight": gold_weight, "actor": actor_sum, "forward_kl": kl_sum,
        "gold_ntp": gold_sum, "total_loss": actor_sum + config["beta"] * kl_sum + config["lambda_ntp"] * gold_sum,
        "max_abs_ratio_delta": max_delta, "gradient_norm_preclip": float(gradient),
        "gradient_probe": diagnostic, "trainable_tensors_with_grad": len(params),
        "frozen_tensors_with_grad": frozen_grads, "lr": optimizer.param_groups[0]["lr"],
        "training_row_indices": indexes, "history_lengths": [route.history_length(rows[i]) for i in indexes],
        "cuda_peak_allocated_B": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_B": torch.cuda.max_memory_reserved(), **counts,
    }
    if measurement is not None:
        update.update(measurement, start_monotonic_ns=started_ns, end_monotonic_ns=ended_ns,
                      windows=len(indexes))
    if record_rewards:
        update.update(reward_counts_percent=reward_counts,
                      nonzero_coefficients=nonzero_coefficients,
                      coefficients=len(indexes) * group * 4,
                      zero_reward_groups=zero_reward_groups,
                      gradient_clipped=float(gradient) > config["grad_clip"])
    append_json(out / "updates.jsonl", update)
    print(update, flush=True)
    return update


def state_copy(params):
    return {name: p.detach().to(device="cpu", copy=True) for name, p in params.items()}


def reset(params, baseline):
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(baseline[name])
            param.grad = None


def changed(params, baseline):
    return [name for name, param in params.items()
            if not torch.equal(param.detach().cpu(), baseline[name])]


def frozen_versions(model):
    return {name: p._version for name, p in model.named_parameters() if not p.requires_grad}


def file_hash(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def receipt(out, path, step):
    identity = {"file": str(path), "bytes": path.stat().st_size, "sha256": file_hash(path), "step": step}
    json_file(out / f"checkpoint-{step}.json", identity)
    return identity


def train_method(route, rows, indexes, params, baseline, config, out, job):
    out.mkdir()
    stages = Stages(out)
    json_file(out / "effective.json", config)
    require_disk(out, config["disk_floor_gib"])
    init = time.monotonic()
    route.config = config
    reset(params, baseline)
    generator = seed_all(config)
    route.model.train()
    optimizer = make_optimizer(config, params)
    frozen = frozen_versions(route.model)

    def continuation(step):
        return {"job_id": job, "unit": config["unit"], "method": config["method"],
                "source_commit": config["source_commit"], "schedule": indexes,
                "windows_consumed": step * config["batch"]}

    json_file(out / "initialized.json", {"seconds": time.monotonic() - init, **continuation(0)})
    for step in (1, 2):
        require_disk(out, config["disk_floor_gib"])
        stages.update = step
        lr = config["lr"] * min(1.0, step / max(1, config["warmup"]))
        for group in optimizer.param_groups:
            group["lr"] = lr
        train_update(route, rows, indexes[step - 1], optimizer, params, generator, config, stages, out)
        path = out / f"step-{step}.pt"
        with stages.stage("save_checkpoint"):
            save(path, route, params, optimizer, generator, step, config, None, continuation(step))
            checkpoint = receipt(out, path, step)
        if step == 1:
            del optimizer, generator
            with stages.stage("reload_checkpoint"):
                # Discard current weights/optimizer/RNG before restoring the disk snapshot.
                reset(params, baseline)
                optimizer = make_optimizer(config, params)
                generator = seed_all(config)
                resumed, _ = restore(path, route, params, optimizer, generator, config,
                                     continuation(step), audit=True)
                if resumed != step or optimizer.param_groups[0]["lr"] != lr:
                    raise RuntimeError("resume did not restore the expected step and learning rate")
            json_file(out / "resumed.json", {
                "checkpoint": checkpoint, "exact_parameter_optimizer_rng_readback": True,
                "optimizer_lr": lr, "cursor": continuation(step), "next_indices": indexes[1],
            })
    del optimizer, generator
    with stages.stage("parameter_reference_audit"):
        changes = changed(params, baseline)
        frozen_ok = frozen == frozen_versions(route.model)
        if not changes or not frozen_ok:
            raise RuntimeError("no actor parameters changed or a frozen parameter was mutated")
        audit = route.audit()
    json_file(out / "parameters.json", {"changed": changes, "trainable_tensors": len(params),
               "unchanged_trainable_tensors": len(params) - len(changes),
               "frozen_tensor_version_counters_unchanged": frozen_ok, "frozen_tensors": len(frozen),
               "reference": audit})

    if config["route"] == "grid":
        with stages.stage("load_evaluation_checkpoint"):
            state = torch.load(path, map_location="cpu", weights_only=False)
            if state["step"] != 2 or state["config"] != config or state["continuation"] != continuation(2):
                raise RuntimeError("wrong GRID evaluation checkpoint")
            restore_parameters(route, params, state, config)
            del state
        evaluate_grid(route, config, out, stages)
    json_file(out / "training_complete.json", {"updates": 2, "checkpoint": checkpoint})


def evaluate_grid(route, config, out, stages):
    with stages.stage("normal_validation"):
        normal = route.evaluate("validation", ("Normal",), config["validation_rows"], out / "validation")
    with stages.stage("five_condition_evaluation"):
        metrics = route.evaluate("validation", CONDITIONS, config["evaluation_rows"], out / "evaluation")
    validate_metrics(normal, metrics)
    json_file(out / "validation.json", normal)
    json_file(out / "evaluation.json", metrics)


def validate_metrics(normal, metrics):
    if set(normal) != {"Normal"} or set(metrics) != set(CONDITIONS):
        raise RuntimeError("incomplete validation or five-condition evaluation")
    if not all(isinstance(record, dict) and record for record in [*normal.values(), *metrics.values()]):
        raise RuntimeError("empty validation or condition result")


def do_train(args):
    config = dict(probe_config(args.unit, args.methods[0]), source_commit=args.commit)
    args.output.mkdir(parents=True, exist_ok=False)
    seed_all(config)
    phases = Stages(args.output)
    with phases.stage("load_b0_reference_schedule"):
        route = route_module(config).Route(config)
        params = {name: p for name, p in route.model.named_parameters() if p.requires_grad}
        rows = route.train_rows()
        indexes = schedule(rows, route, config)
        baseline = state_copy(params)
    json_file(args.output / "identity.json", {
        "unit": args.unit, "host": platform.node(), "pid": os.getpid(), "cwd": os.getcwd(),
        "python": sys.executable, "argv": sys.argv, "source_commit": args.commit,
        "job_id": args.job, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "cuda_index": torch.cuda.current_device(), "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "assets": route.identity, "training_rows": len(rows), "schedule": indexes,
        "history_lengths": [[route.history_length(rows[i]) for i in index] for index in indexes],
        "trainable": {name: {"shape": list(p.shape), "dtype": str(p.dtype)} for name, p in params.items()},
    })
    failed = []
    for method in args.methods:
        out = args.output / method
        try:
            config = dict(probe_config(args.unit, method), source_commit=args.commit)
            train_method(route, rows, indexes, params, baseline, config, out, args.job)
        except Exception as error:
            failed.append(method)
            out.mkdir(exist_ok=True)
            (out / "failure.txt").write_text(traceback.format_exc())
            print(f"{args.unit}/{method}: {error}", file=sys.stderr, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    if failed:
        raise RuntimeError(f"{args.unit} failed training or GRID evaluation: {failed}")


def do_evaluate(args):
    out = args.output
    config = dict(probe_config(args.unit, args.method), source_commit=args.commit)
    if config["route"] != "llama":
        raise RuntimeError("GRID checkpoint evaluation is done in the training worker")
    checkpoint = out / "step-2.pt"
    stages = Stages(out)
    stages.update = 2
    with stages.stage("load_evaluation_checkpoint"):
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        provenance = state["continuation"]
        if (state["config"] != config or state["step"] != 2 or provenance["job_id"] != args.job
                or provenance["windows_consumed"] != 2 * config["batch"]):
            raise RuntimeError("LLaMA evaluation checkpoint provenance differs")
        config["checkpoint_identity"] = state["identity"]
        saved = state["parameters"]
        del state
        gc.collect()
    module = route_module(config)
    with stages.stage("native_validation_and_five_condition_evaluation"):
        metrics = module.evaluate_checkpoint(config, saved, "validation", CONDITIONS,
                                             config["evaluation_rows"], out / "evaluation")
    # Normal is the selection readout on the same fixed validation users.
    normal = {"Normal": metrics["Normal"]}
    validate_metrics(normal, metrics)
    json_file(out / "validation.json", normal)
    json_file(out / "evaluation.json", metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    children = parser.add_subparsers(dest="action", required=True)
    for action in ("train", "evaluate"):
        command = children.add_parser(action)
        command.add_argument("--unit", required=True)
        command.add_argument("--commit", required=True)
        command.add_argument("--job", required=True)
        command.add_argument("--output", type=Path, required=True)
        if action == "train":
            command.add_argument("--methods", nargs="+", choices=METHODS, default=[*METHODS])
        else:
            command.add_argument("--method", choices=METHODS, required=True)
    args = parser.parse_args()
    if args.action == "train":
        do_train(args)
    else:
        do_evaluate(args)


if __name__ == "__main__":
    with close_compile_workers():
        main()
