"""New optimizer stage from the fixed B0 of either Experiment E route."""

import argparse
import importlib
import json
import os
import platform
import numpy as np
import random
import sys
import time
from pathlib import Path

import torch

from objective import action_indices, candidate_and_reference, log_distributions
from objective import reward_and_advantage, sample
from runtime import Stages, append_json, json_file, require_disk, restore, save


CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")


def load_config(path, mode):
    config = json.loads(path.read_text())
    config["assets"] = json.loads((path.parent / config.pop("asset_file")).read_text())
    budgets = {key: config.pop(key) for key in ("probe", "capacity", "formal")}
    config.update(budgets[mode], mode=mode)
    return config


def route_module(config):
    package = Path(__file__).resolve().parent
    sys.path.insert(0, str(package.parent))
    return importlib.import_module(f"{package.name}.{config['route']}_route")


def ranked_probe_indices(rows, route, count, seed):
    if len(rows) < count:
        raise ValueError("probe requests more distinct rows than the training split")
    order = list(range(len(rows)))
    rng = random.Random(seed)
    candidates = rng.sample(order, min(4096, len(order)))
    candidates.sort(key=lambda i: route.history_length(rows[i]))
    # Spread across the length distribution, including the longest global row.
    longest = max(order, key=lambda i: route.history_length(rows[i]))
    candidates = [i for i in candidates if i != longest]
    selected = [candidates[k * (len(candidates) - 1) // max(1, count - 2)]
                for k in range(count - 1)]
    selected.append(longest)
    rng.shuffle(selected)
    if len(set(selected)) != count:
        raise ValueError("duplicate indices in bounded probe selection")
    return selected


def update_indices(rows, route, config):
    count = config["batch"] * config["updates"]
    if config["mode"] != "formal":
        return ranked_probe_indices(rows, route, count, config["seed"])
    if count > len(rows):
        raise ValueError("formal budget exceeds one pass over the training examples")
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(config["seed"]))
    return order[:count].tolist()


def probe_parameter(params):
    name = next((key for key in reversed(params)
                 if "lora_B" in key and params[key].numel() < 100_000), None)
    if name is None:
        name = next(key for key in reversed(params) if params[key].numel() < 100_000)
    return name, params[name]


def parameter_gradient(loss, candidate):
    gradient, = torch.autograd.grad(loss, candidate, retain_graph=True, allow_unused=True)
    return None if gradient is None else gradient.detach()


def create_optimizer(config, params):
    return getattr(torch.optim, config["optimizer"])(
        params.values(), lr=config["lr"], betas=tuple(config["betas"]),
        eps=config["adam_eps"], weight_decay=config["weight_decay"], foreach=False,
    )


def train_update(route, optimizer, generator, rows, indices, params, config, monitor, output):
    optimizer.zero_grad(set_to_none=True)
    start = time.monotonic()
    gold_weight = sum(route.gold_weight(rows[i]) for i in indices)
    normalizer = len(indices) * config["group"] * 4
    totals = {"hit": 0, "any": 0, "mixed": 0, "zero": 0, "one": 0, "invalid": 0,
              "duplicates": 0, "actor": 0., "kl": 0., "gold": 0., "max_abs_ratio_delta": 0.}
    diagnose = config["mode"] == "probe"
    probe_name, parameter = probe_parameter(params)
    actor_probe = torch.zeros_like(parameter) if diagnose else None
    ref_probe = torch.zeros_like(parameter) if diagnose else None
    gold_probe = torch.zeros_like(parameter) if diagnose else None
    scaler_candidate = 1.0 / normalizer
    for slot, idx in enumerate(indices):
        row = rows[idx]
        with monitor.stage("generation"), route.policy(), torch.no_grad():
            if hasattr(route, "sample"):
                sids, old = route.sample(row, config["group"], generator)
            else:
                sids, old = sample(route, row, config["group"], generator)
            target = torch.as_tensor(route.target(row), device=sids.device, dtype=torch.long)
            if sids.shape != (config["group"], 4) or old.shape != sids.shape or target.shape != (4,):
                append_json(output / "malformed.jsonl", {
                    "step": monitor.update, "row": idx, "shape": list(sids.shape),
                    "old_shape": list(old.shape), "target_shape": list(target.shape),
                    "returned_ids": sids.cpu().tolist(),
                })
                raise ValueError("invalid candidate, target or old score shape")
            if not bool(torch.isfinite(old).all()) or tuple(target.tolist()) not in route.catalog:
                raise ValueError(f"invalid old score or training target binding for row {idx}")
            rewards, advantages, valid = reward_and_advantage(sids, target, route.catalog)
        hits = int(rewards.sum())
        totals["hit"] += hits
        totals["any"] += int(hits > 0)
        totals["mixed"] += int(0 < hits < config["group"])
        totals["zero"] += int(hits == 0)
        totals["one"] += int(hits == config["group"])
        totals["invalid"] += int((~valid).sum())
        totals["duplicates"] += len(sids) - len(set(map(tuple, sids.tolist())))
        row_actor = 0.
        row_kl = 0.
        row_ratio = 0.
        if diagnose or slot < config["diagnostic_rows"]:
            append_json(output / "candidates.jsonl", {
                "step": monitor.update, "row": idx, "slot": slot,
                "history_length": route.history_length(row), "target": target.tolist(),
                "source_row": route.row_key(row) if hasattr(route, "row_key") else None,
                "candidates": sids.tolist(), "old_logp": old.tolist(), "valid": valid.tolist(),
                "reward": rewards.tolist(), "advantages": advantages.tolist(),
            })
        portions = list(sids.split(config["candidate_chunk"]))
        with route.policy():
            # Reference forwards finish and any shared parameter substitutions
            # are restored before a differentiable policy graph is constructed.
            with monitor.stage("reference"), torch.no_grad(), route.reference():
                references = [log_distributions(route.action_logits(row, ids)) for ids in portions]
            offset = 0
            for ids, reference in zip(portions, references):
                end = offset + len(ids)
                with monitor.stage("actor_forward"):
                    current = log_distributions(route.action_logits(row, ids))
                    actor, kl, ratio = candidate_and_reference(
                        current, reference, action_indices(ids, route.supports), old[offset:end],
                        advantages[offset:end], config["epsilon"])
                    ratio_delta = float((ratio - 1).abs().max())
                    combined = (actor + config["beta"] * kl) * scaler_candidate
                    if not bool(torch.isfinite(combined)):
                        raise FloatingPointError(f"nonfinite actor/KL at row {idx}")
                if diagnose:
                    with monitor.stage("branch_gradient_check"):
                        if hits and hits < config["group"]:
                            gradient = parameter_gradient(actor * scaler_candidate, parameter)
                            if gradient is not None:
                                actor_probe.add_(gradient)
                        gradient = parameter_gradient(kl * scaler_candidate, parameter)
                        if gradient is not None:
                            ref_probe.add_(gradient)
                with monitor.stage("actor_reference_backward"):
                    combined.backward()
                row_actor += float(actor.detach())
                row_kl += float(kl.detach())
                row_ratio = max(row_ratio, ratio_delta)
                offset = end
                del current, actor, kl, combined
        with monitor.stage("gold_forward"):
            gold = route.gold(row)
            contribution = gold * (route.gold_weight(row) / gold_weight)
            if not bool(torch.isfinite(contribution)):
                raise FloatingPointError(f"nonfinite gold NTP at row {idx}")
        if diagnose:
            with monitor.stage("branch_gradient_check"):
                gradient = parameter_gradient(contribution, parameter)
                if gradient is not None:
                    gold_probe.add_(gradient)
        with monitor.stage("gold_backward"):
            (config["lambda_ntp"] * contribution).backward()
        totals["actor"] += row_actor * scaler_candidate
        totals["kl"] += row_kl * scaler_candidate
        totals["gold"] += float(contribution.detach())
        totals["max_abs_ratio_delta"] = max(totals["max_abs_ratio_delta"], row_ratio)
        if diagnose or slot < config["diagnostic_rows"]:
            append_json(output / "group_losses.jsonl", {
                "step": monitor.update, "row": idx, "actor_mean": row_actor / (len(sids) * 4),
                "kl_mean": row_kl / (len(sids) * 4), "gold_ntp": float(gold.detach()),
                "max_abs_ratio_delta": row_ratio,
            })

    with monitor.stage("optimizer_step"):
        grad_count = sum(param.grad is not None for param in params.values())
        if grad_count != len(params):
            missing = [name for name, param in params.items() if param.grad is None]
            raise RuntimeError(f"trainable parameters disconnected from all losses: {missing}")
        grad_norm = torch.nn.utils.clip_grad_norm_(
            list(params.values()), config["grad_clip"], error_if_nonfinite=True, foreach=False)
        before = parameter.detach().clone() if diagnose else None
        optimizer.step()
        if diagnose:
            totals.update({
                "gradient_probe_parameter": probe_name,
                "actor_grad_norm_probe": float(actor_probe.float().norm()),
                "kl_grad_norm_probe_without_beta": float(ref_probe.float().norm()),
                "gold_grad_norm_probe_without_lambda": float(gold_probe.float().norm()),
                "parameter_delta_norm": float((parameter.detach() - before).float().norm()),
            })
        optimizer_state_B = sum(value.numel() * value.element_size()
                                for state in optimizer.state.values()
                                for value in state.values() if torch.is_tensor(value))
    totals.update({
        "step": monitor.update, "pid": os.getpid(), "end_unix": time.time(),
        "wall_sec": time.monotonic() - start, "gradient_norm_preclip": float(grad_norm),
        "parameter_tensors_with_grad": grad_count, "optimizer_state_B": optimizer_state_B,
        "groups": len(indices), "candidates_per_group": config["group"], "gold_weight": gold_weight,
        "history_lengths": [route.history_length(rows[i]) for i in indices],
        "learning_rate": optimizer.param_groups[0]["lr"],
    })
    append_json(output / "updates.jsonl", totals)
    print(json.dumps(totals, ensure_ascii=False), flush=True)


def evaluate_training(route, config, monitor, output):
    with monitor.stage("validation"):
        metrics = route.evaluate("validation", ("Normal",), config["validation_rows"], output)
    json_file(output / "metrics.json", metrics)
    return metrics["Normal"][config["select_metric"]]


def synchronize_capacity(phase, timeout=300):
    folder = os.environ.get("E_CAPACITY_SYNC")
    label = os.environ.get("E_CAPACITY_REPLICA")
    if folder is None:
        return
    folder = Path(folder)
    with (folder / f"{phase}-{label}.json").open("x") as stream:
        json.dump({"unix": time.time(), "pid": os.getpid(), "phase": phase}, stream)
    deadline = time.monotonic() + timeout
    while len(list(folder.glob(f"{phase}-*.json"))) < 2:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"capacity peer did not reach {phase}")
        time.sleep(.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("probe", "capacity", "formal"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--authorize-formal", action="store_true")
    args = parser.parse_args()
    if args.mode == "formal" and not args.authorize_formal:
        parser.error("formal training requires an explicitly authorized launch")
    config = load_config(args.config, args.mode)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    require_disk(output, config["disk_floor_gib"])
    json_file(output / "effective.json", config)
    monitor = Stages(output, config["profile_phases"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    generator = torch.Generator(device="cuda").manual_seed(config["candidate_seed"])
    with monitor.stage("load_b0_and_reference"):
        route = route_module(config).Route(config)
    if hasattr(route, "configure_output"):
        route.configure_output(output)
    route.model.train()
    params = {name: param for name, param in route.model.named_parameters() if param.requires_grad}
    optimizer = create_optimizer(config, params)
    rows = route.train_rows()
    indices = update_indices(rows, route, config)
    json_file(output / "identity.json", {
        "assets": route.identity, "argv": sys.argv, "python": sys.executable,
        "torch": torch.__version__, "cuda": torch.version.cuda, "host": platform.node(),
        "cwd": os.getcwd(), "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device": torch.cuda.get_device_name(), "train_rows": len(rows), "schedule": indices,
        "trainable": {name: {"shape": list(p.shape), "dtype": str(p.dtype),
                             "elements": p.numel()} for name, p in params.items()},
    })
    completed, best = 0, None
    if args.resume:
        completed, best = restore(args.resume, route, params, optimizer, generator, config)
        if args.mode == "formal" and best is not None and not Path(best["checkpoint"]).is_file():
            raise FileNotFoundError(f"prior selected checkpoint is unavailable: {best['checkpoint']}")
    for update in range(completed + 1, config["updates"] + 1):
        if args.mode == "capacity":
            synchronize_capacity(f"step-{update:06d}-ready", config["timeout_seconds"])
        require_disk(output, config["disk_floor_gib"])
        monitor.update = update
        warmup = config["warmup"]
        multiplier = min(1., update / max(1, warmup))
        for group in optimizer.param_groups:
            group["lr"] = config["lr"] * multiplier
        start = (update - 1) * config["batch"]
        selected = indices[start:start + config["batch"]]
        train_update(route, optimizer, generator, rows, selected, params, config, monitor, output)
        if args.mode == "capacity":
            continue
        if update % config["validate_every"] == 0 or update == config["updates"]:
            optimizer.zero_grad(set_to_none=True)
            val_out = output / f"validation-{update:06d}"
            val_out.mkdir()
            result = evaluate_training(route, config, monitor, val_out)
            improved = best is None or (
                result > best["score"] if config["maximize"] else result < best["score"])
            if improved:
                best = {"step": update, "score": result}
                if args.mode == "formal":
                    best["checkpoint"] = str(output / f"best-{update:06d}.pt")
            with monitor.stage("save"):
                # Write the new immutable winner before publishing a last.pt that
                # points at it. An interruption leaves the prior last.pt usable.
                if improved and args.mode == "formal":
                    save(Path(best["checkpoint"]), route, params, optimizer, generator, update, config, best)
                save(output / "last.pt", route, params, optimizer, generator, update, config, best)
                if improved and args.mode == "probe":
                    save(output / "best.pt", route, params, optimizer, generator, update, config, best)
            if args.mode == "probe":
                with monitor.stage("strict_reload"):
                    check_step, check_best = restore(
                        output / "last.pt", route, params, optimizer, generator, config)
                    if check_step != update or check_best != best:
                        raise ValueError("checkpoint training state failed round-trip")
    if args.mode == "capacity":
        synchronize_capacity("updated", config["timeout_seconds"])
    if hasattr(route, "audit"):
        json_file(output / "route_audit.json", route.audit())
    json_file(output / "completed.json", {"updates": config["updates"], "best": best,
                                         "strict_reload": args.mode == "probe"})


if __name__ == "__main__":
    main()
