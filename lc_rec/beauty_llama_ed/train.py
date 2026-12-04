"""Bounded or formal training of the Beauty encoder–decoder."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from transformers import get_cosine_schedule_with_warmup

from lc_rec.beauty_history_attention.identity import require, sha
from lc_rec.beauty_history_attention.prediction_store import atomically_write_json
from .data import Data, pack
from .state import atomic_save, build, cpu_state, digest, digests, load_exact, restore_rng, rng, trainable_state

from .train_config import CONFIG, config_at

GAS = 8


def gpu_batch(batch):
    return {name: tensor.to("cuda:0") for name, tensor in batch.items()}


def memory(stage):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return dict(stage=stage, allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                device_free=free, device_total=total)


def event(kind, **record):
    print(json.dumps(dict(event=kind, utc=time.time(), **record), allow_nan=False), flush=True)


def train_step(model, batch):
    with torch.autocast("cuda", torch.bfloat16):
        loss, logits = model(**batch)
    require(bool(torch.isfinite(loss)), "nonfinite loss")
    (loss / GAS).backward()
    return float(loss.detach()), logits.detach()


def optimizer_for(named, recipe):
    regular = [p for name, p in named.items() if not name.endswith(("norm.weight", ".bias"))]
    exempt = [p for name, p in named.items() if name.endswith(("norm.weight", ".bias"))]
    groups = [dict(params=regular, weight_decay=recipe["weight_decay"]),
              dict(params=exempt, weight_decay=0.0)]
    optim = torch.optim.AdamW(groups, lr=recipe["learning_rate"], betas=(.9, .999),
                              eps=1e-8, foreach=False)
    ids = [id(p) for g in optim.param_groups for p in g["params"]]
    require(len(ids) == len(set(ids)) and set(ids) == {id(p) for p in named.values()},
            "optimizer coverage is not unique and complete")
    return optim, [[name for name, p in named.items() if id(p) in {id(q) for q in g["params"]}]
                   for g in optim.param_groups]


@torch.no_grad()
def validate(model, data, limit):
    tick = time.monotonic()
    model.eval()
    weighted, true_rows, counts = [], 0, []
    with torch.autocast("cuda", torch.bfloat16):
        for count, batch in data.valid_batches(limit):
            _, logits = model(**gpu_batch(batch))
            # Keep the fixed eight-row execution shape, exclude duplicated tail
            # filler rows from the genuine validation-token denominator.
            labels = batch["labels"][:count].to(logits.device)
            loss = torch.nn.functional.cross_entropy(
                (logits[:count] / model.temperature).flatten(0, 1), labels.flatten())
            require(bool(torch.isfinite(loss)), "nonfinite validation loss")
            weighted.append(float(loss) * count)
            true_rows += count
            counts.append(count)
    model.train()
    require(true_rows == limit and len(counts) == math.ceil(limit / 8), "validation coverage")
    return dict(loss=math.fsum(weighted) / true_rows, valid_rows=true_rows, raw_rows=len(data.valid),
                batches=len(counts), padded_rows=len(counts)*8 - true_rows, last_true_rows=counts[-1],
                token_mean_times_genuine_rows=math.fsum(weighted), seconds=time.monotonic()-tick,
                memory=memory("validation"))


def probe_names(named):
    return [n for n in named if n.startswith("cross.") or n in {
        "backbone.model.embed_tokens.weight", "backbone.lm_head.weight",
        "backbone.model.layers.0.self_attn.q_proj.lora_A.default.weight",
        "backbone.model.layers.0.self_attn.q_proj.lora_B.default.weight"}]


def checkpoint_parity(model, batch, named):
    """Compare actual gradients of both executions from identical dropout RNG."""
    initial = rng()
    samples = {}
    for enabled in (False, True):
        model.checkpointing = enabled
        restore_rng(initial)
        tick = time.monotonic()
        loss, _ = train_step(model, batch)
        samples[enabled] = (loss, {n: named[n].grad.detach().cpu() for n in probe_names(named)})
        model.zero_grad(set_to_none=True)
        event("checkpoint_mode", enabled=enabled, loss=loss, seconds=time.monotonic()-tick,
              memory=memory("checkpoint_mode"))
    restore_rng(initial)
    base, trial = samples[False], samples[True]
    require(abs(base[0] - trial[0]) <= 1e-6, "checkpoint loss drift")
    stats = {}
    for name, left in base[1].items():
        right = trial[1][name]
        delta = (left - right).abs()
        stats[name] = dict(max_abs=float(delta.max()), l2=float(delta.norm()),
                           reference_norm=float(left.norm()))
        torch.testing.assert_close(left, right, rtol=2e-3, atol=1e-6, msg=name)
    return dict(loss_without=base[0], loss_with=trial[0], gradients=stats)


def checkpoint_state(model, optim, scheduler, *, binding, cursor, best, validation):
    pending = {n: p.grad.detach().cpu() for n, p in trainable_state(model).items() if p.grad is not None}
    require(bool(pending) == bool(cursor % GAS), "pending gradient count disagrees with cursor")
    return dict(schema=1, binding=binding, cursor=cursor, update=cursor//GAS, best=best,
                validation=validation, trainable=cpu_state(model), optimizer=optim.state_dict(),
                scheduler=scheduler.state_dict(), random=rng(), pending=pending)


def exact_tree(left, right, path="state"):
    """Verify every restored optimizer, scheduler and RNG entry, including tensors."""
    if isinstance(left, torch.Tensor):
        require(isinstance(right, torch.Tensor) and left.dtype == right.dtype
                and torch.equal(left.cpu(), right.cpu()), f"restored tensor differs: {path}")
    elif isinstance(left, dict):
        require(left.keys() == right.keys(), f"restored mapping differs: {path}")
        for key in left:
            exact_tree(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (tuple, list)):
        require(type(left) is type(right) and len(left) == len(right), f"restored sequence differs: {path}")
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            exact_tree(a, b, f"{path}.{i}")
    elif hasattr(left, "dtype") and hasattr(left, "shape"):
        require((left == right).all(), f"restored array differs: {path}")
    else:
        require(left == right, f"restored scalar differs: {path}")


def restore(path, model, optim, scheduler, binding):
    state = torch.load(path, map_location="cpu", weights_only=False)
    require(state["schema"] == 1 and state["binding"] == binding, "checkpoint binding drift")
    load_exact(model, state["trainable"])
    optim.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    named = trainable_state(model)
    cursor = state["cursor"]
    require(state["update"] == cursor // GAS and scheduler.last_epoch == cursor // GAS,
            "optimizer schedule disagrees with checkpoint cursor")
    require(state["pending"].keys() == (named.keys() if cursor % GAS else {}.keys()),
            "checkpoint pending-gradient keys mismatch")
    for name, gradient in state["pending"].items():
        p = named[name]
        require(p.shape == gradient.shape and p.dtype == gradient.dtype, "pending gradient mismatch")
        p.grad = gradient.to(p.device)
    require(all(digest(value) == digest(named[n]) for n, value in state["trainable"].items()),
            "strict model values not restored")
    require(all(digest(value) == digest(named[n].grad) for n, value in state["pending"].items()),
            "strict gradient values not restored")
    exact_tree(state["optimizer"], optim.state_dict(), "optimizer")
    exact_tree(state["scheduler"], scheduler.state_dict(), "scheduler")
    restore_rng(state["random"])
    exact_tree(state["random"], rng(), "RNG")
    event("exact_restoration_audit", trainable_tensors=len(named),
          pending_tensors=len(state["pending"]), optimizer_entries=len(state["optimizer"]["state"]),
          scheduler_and_rng="all entries exact")
    return cursor, state["best"], state["validation"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=CONFIG, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--source-commit", required=True)
    ap.add_argument("--scope", choices=("preflight", "formal"), required=True)
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bounded-interrupt", action="store_true")
    args = ap.parse_args()

    config = config_at(args.config)
    preflight = args.scope == "preflight"
    require(not args.bounded_interrupt or (preflight and not args.resume), "invalid recovery probe")
    require(os.environ.get("BEAUTY_ED_SCOPE") == args.scope and os.environ.get("GRID_JOB_ID"),
            "training requires the scoped independent runner")
    torch.manual_seed(config["recipe"]["seed"])
    torch.set_num_threads(4)
    data = Data(config)
    plan = list(data.replay(config["preflight"]["epochs"] if preflight else config["recipe"]["epochs"],
                            config["preflight"]["microbatches_per_epoch"] if preflight else None))
    per_epoch = len(plan[0])
    batches = [batch for epoch in plan for batch in epoch]
    limit = min(len(data.valid), config["preflight"]["validation_rows"]) if preflight else len(data.valid)
    recipe = config["recipe"]
    require(len(batches) % GAS == 0, "plan must end on an optimizer boundary")
    require(len(data.train.prompts) == 17 and len(data.test) * 2 == len(data.valid), "data profile drift")
    if not preflight:
        require(len(batches)//GAS == 8214, "unexpected formal plan length")
    binding = dict(source_commit=args.source_commit, config_sha=sha(args.config),
                   base_config_sha=sha(config["base_config"]), scope=args.scope,
                   plan_sha=hashlib.sha256(json.dumps(plan, separators=(",", ":")).encode()).hexdigest(),
                   tokenizer=data.tokenizer_identity, assets=data.asset_identity, per_epoch=per_epoch,
                   validation_limit=limit)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    attempt = args.output / f"attempt-{args.attempt}"
    attempt.mkdir()
    checkpoint = args.output / "latest.pt"
    start = time.monotonic()
    model, build_record = build(config, data.tokenizer, quantized=True)
    event("loaded", seconds=time.monotonic()-start, memory=memory("model_loaded"))
    model.train()
    named = trainable_state(model)
    optim, groups = optimizer_for(named, recipe)
    total_steps = len(batches) // GAS
    warmup = math.ceil(total_steps * recipe["warmup_ratio"])
    scheduler = get_cosine_schedule_with_warmup(optim, num_warmup_steps=warmup, num_training_steps=total_steps)
    atomically_write_json(attempt / "effective.json",
                          dict(binding=binding, effective_config=config, argv=sys.argv, cwd=os.getcwd(),
                               python=sys.executable, cuda=os.environ["CUDA_VISIBLE_DEVICES"],
                               dataset_rows=dict(train=len(data.train), valid=len(data.valid), test=len(data.test)),
                               presentations_per_epoch=per_epoch*8, update_boundaries=[
                                   e*per_epoch//GAS for e in range(1, len(plan)+1)],
                               accumulation=GAS, optimizer=dict(name="AdamW", groups=groups),
                               scheduler=dict(name="cosine", warmup=warmup, total_steps=total_steps),
                               model=build_record))
    cursor, best, evaluations = 0, None, []
    if args.resume:
        tick = time.monotonic()
        cursor, best, evaluations = restore(checkpoint, model, optim, scheduler, binding)
        event("restored", cursor=cursor, pending_microbatches=cursor % GAS, pending_tensors=sum(
            p.grad is not None for p in named.values()), seconds=time.monotonic()-tick)
    end_probe = per_epoch + config["preflight"]["recovery_probe_microbatches"]
    if preflight and not args.resume:
        first = gpu_batch(data.train_batch(*batches[0]))
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            first_loss, first_logits = model(**first)
            logp = (first_logits.double() / model.temperature).log_softmax(-1)
            reference = -logp.gather(-1, first["labels"].unsqueeze(-1)).mean()
            require(abs(float(reference) - float(first_loss)) < 4e-6, "independent target CE mismatch")
        event("loss_audit", loss=float(first_loss), independent_loss=float(reference),
              labels=first["labels"].cpu().tolist(), decoder_ids=first["decoder_ids"].cpu().tolist())
        # Actual final validation microbatch: six genuine rows, two fixed fillers.
        tail_count = len(data.valid) % 8
        if tail_count:
            tail_rng = rng()
            model.eval()
            tail_rows = [data.valid[i] for i in range(len(data.valid)-tail_count, len(data.valid))]
            tail_rows += [data.valid[i] for i in range(8-tail_count)]
            tail = gpu_batch(pack(data.legacy(tail_rows), data.positions))
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                _, tail_logits = model(**tail)
            actual = torch.nn.functional.cross_entropy(
                (tail_logits[:tail_count]/model.temperature).flatten(0, 1), tail["labels"][:tail_count].flatten())
            independent = -(tail_logits[:tail_count].double()/model.temperature).log_softmax(-1).gather(
                -1, tail["labels"][:tail_count, :, None]).mean()
            require(abs(float(actual)-float(independent)) < 4e-6, "genuine tail validation CE mismatch")
            event("validation_tail_audit", actual_row_indices=list(range(len(data.valid)-tail_count, len(data.valid))),
                  genuine_rows=tail_count, filler_rows=8-tail_count, loss=float(actual),
                  independent=float(independent), labels=tail["labels"].cpu().tolist())
            model.train()
            restore_rng(tail_rng)
        initial_frozen = digests(model, trainable=False)
        initial_trainable = digests(model, trainable=True)
    trace = []
    cross_oracle = {}
    for index in range(cursor, len(batches)):
        tick = time.monotonic()
        rows, templates = batches[index]
        batch = gpu_batch(data.train_batch(rows, templates))
        loss, _ = train_step(model, batch)
        done = index + 1
        boundary = done % GAS == 0
        if boundary:
            require(all(p.grad is not None for p in named.values()), "missing optimizer gradient")
            norms = ({n: float(named[n].grad.norm()) for n in probe_names(named)} if preflight else {})
            grad = float(torch.nn.utils.clip_grad_norm_(named.values(), 1., error_if_nonfinite=True,
                                                         foreach=False))
            learning_rate = optim.param_groups[0]["lr"]
            optim.step()
            scheduler.step()
            optim.zero_grad(set_to_none=True)
            event("update", step=done//GAS, learning_rate=learning_rate, grad_norm=grad, critical_grad_norms=norms)
        if preflight or boundary:
            record = dict(cursor=done, loss=loss, seconds=time.monotonic()-tick)
            if preflight:
                record.update(rows=rows, templates=templates)
            if preflight and per_epoch < done <= end_probe:
                record["parameters_or_pending"] = {
                    n: digest(named[n] if boundary else named[n].grad) for n in probe_names(named)}
                trace.append({key: value for key, value in record.items() if key != "seconds"})
                cross_oracle[done] = {
                    n: (named[n] if boundary else named[n].grad).detach().cpu()
                    for n in probe_names(named) if n.startswith("cross.")
                    and n.endswith((".query.weight", ".norm.weight"))}
            event("microbatch", **record)
        if done % per_epoch == 0:
            validation = validate(model, data, limit)
            validation.update(epoch=done//per_epoch, cursor=done, updates=done//GAS, pending=done % GAS)
            evaluations.append(validation)
            if best is None or validation["loss"] < best["loss"]:
                best = validation
                tick = time.monotonic()
                name = f"selection-epoch-{validation['epoch']}.pt"
                atomic_save(args.output / name, dict(binding=binding, selection=best, trainable=cpu_state(model)))
                event("selection", validation=best, seconds=time.monotonic()-tick)
            tick = time.monotonic()
            atomic_save(checkpoint, checkpoint_state(model, optim, scheduler, binding=binding,
                                                     cursor=done, best=best, validation=evaluations))
            event("checkpoint", cursor=done, pending=done % GAS, seconds=time.monotonic()-tick,
                  bytes=checkpoint.stat().st_size, memory=memory("saved"))
        if preflight and done == end_probe:
            file = args.output / "resume-reference.json"
            if args.bounded_interrupt:
                frozen = digests(model, trainable=False)
                require(frozen == initial_frozen and all(p.grad is None for p in model.parameters()
                                                         if not p.requires_grad), "frozen backbone mutated")
                evolved = digests(model, trainable=True)
                require(all(evolved[n] != initial_trainable[n] for n in probe_names(named)),
                        "critical trainable failed to update")
                parity = checkpoint_parity(model, {k: v[:1].contiguous() for k, v in batch.items()}, named)
                atomically_write_json(attempt / "training-probes.json",
                                      dict(frozen_before=initial_frozen, frozen_after=frozen,
                                           trainable_before=initial_trainable, trainable_after=evolved,
                                           checkpoint_parity=parity))
                atomically_write_json(file, trace)
                atomic_save(args.output / "resume-cross-oracle.pt", cross_oracle)
                event("intentional_stop_after_reference", actual_cursor=done, saved_cursor=per_epoch)
                return
            require(args.resume, "resume oracle is only valid after process restart")
            reference = json.loads(file.read_bytes())
            require(len(reference) == len(trace), "resume reference coverage differs")
            residuals = {}
            reference_tensors = torch.load(args.output / "resume-cross-oracle.pt", map_location="cpu", weights_only=True)
            for expected, actual in zip(reference, trace, strict=True):
                keys = ("cursor", "loss", "rows", "templates")
                require(all(expected[key] == actual[key] for key in keys), "resume input/cursor/loss drift")
                cursor_number = expected["cursor"]
                before, after = (r["parameters_or_pending"] for r in (expected, actual))
                require(before.keys() == after.keys(), "resume probe keys differ")
                for name in before:
                    if before[name] != after[name]:
                        require(name in cross_oracle[cursor_number], f"resume diverged in {name}")
                        left = reference_tensors[cursor_number][name]
                        right = cross_oracle[cursor_number][name]
                        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-8, msg=name)
                        residuals[f"{cursor_number}:{name}"] = float((left-right).abs().max())
            event("resume_reference_verified", first=per_epoch+1, last=end_probe, records=len(trace),
                  exact=not residuals, max_abs_tensor_residuals=residuals, rtol=1e-5, atol=1e-8)
    atomically_write_json(args.output / "complete.json",
                          dict(scope=args.scope, binding=binding, best=best, evaluations=evaluations,
                               selected_file=f"selection-epoch-{best['epoch']}.pt",
                               selected_sha256=sha(args.output / f"selection-epoch-{best['epoch']}.pt"), updates=total_steps,
                               seconds=time.monotonic()-start, memory=memory("training_complete")))


if __name__ == "__main__":
    main()
