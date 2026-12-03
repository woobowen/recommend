"""Frozen Prompt0 / V2 conditions with a target-position beam search."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import torch

from lc_rec.beauty_history_attention.evaluate import paired_inputs, read_replay, verify_prediction
from lc_rec.beauty_history_attention.formal import REPLAY
from lc_rec.beauty_history_attention.identity import require, sha
from lc_rec.beauty_history_attention.prediction_store import (
    CONDITIONS, open_store, read_json, verify_final,
)
from lc_rec.shuffle_v2.core import canonical_sha256
from .data import Data
from .state import build, digest, digests, load_exact
from .train import event, memory
from .train_config import CONFIG, config_at

BEAMS = 20


def padded(sources, left=False):
    """Make a length mask independent of the numeric value of a valid token."""
    width = max(map(len, sources))
    ids = torch.zeros((len(sources), width), dtype=torch.long, device="cuda")
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, row in enumerate(sources):
        start = width - len(row) if left else 0
        ids[i, start:start + len(row)] = ids.new_tensor(row)
        mask[i, start:start + len(row)] = True
    return ids, mask


def reorder_self(past, parents):
    return tuple(tuple(tensor.index_select(0, parents) for tensor in layer) for layer in past)


@torch.no_grad()
def beam(model, source_ids, source_mask, sid_positions, *, use_cache=True):
    """HF 4.31's fixed-depth beam scoring, with forced EOS at target position 4.

    At the four SID steps only non-EOS entries can be finite, so native scorer
    takes the first 20 of the top 40. At EOS the 20 finite continuations become
    the final hypotheses and the lower, masked entries are discarded.
    """
    samples = source_ids.shape[0]
    device = source_ids.device
    with torch.autocast(device.type, torch.bfloat16):
        encoded = model.encode(source_ids, source_mask)
        owners = torch.arange(samples, device=device).repeat_interleave(BEAMS)
        masks = source_mask.index_select(0, owners)
        encoded_beams = encoded.index_select(0, owners)
        projected = ({k: tuple(x.index_select(0, owners) for x in kv)
                      for k, kv in model.project_memory(encoded).items()} if use_cache else None)
        prefix = torch.ones((samples * BEAMS, 1), device=device, dtype=torch.long)
        scores = torch.full((samples, BEAMS), -1e9, device=device)
        scores[:, 0] = 0.
        past, ancestry = None, []
        for step, allowed in enumerate((*sid_positions, (2,))):
            step_ids = prefix[:, -1:] if use_cache else prefix
            logits, layer_cache = model.decode(step_ids, encoded_beams, masks, past=past,
                                                projected=projected, cache=use_cache)
            logp = logits[:, -1, :].log_softmax(-1)
            vocab = logp.shape[-1]
            keep = torch.zeros(vocab, dtype=torch.bool, device=device)
            keep[list(allowed)] = True
            expanded = logp.masked_fill(~keep, -torch.inf).unflatten(0, (samples, BEAMS))
            top_scores, top = torch.topk((expanded + scores[:, :, None]).flatten(1), 2 * BEAMS,
                                         dim=1, largest=True, sorted=True)
            top = top[:, :BEAMS]
            scores = top_scores[:, :BEAMS]
            parents = (top // vocab + torch.arange(samples, device=device)[:, None] * BEAMS).flatten()
            tokens = (top % vocab).flatten()
            require(torch.equal(parents // BEAMS, owners), "beam ancestry crossed sources")
            ancestry.append((parents % BEAMS).view(samples, BEAMS).cpu().tolist())
            prefix = torch.cat((prefix.index_select(0, parents), tokens[:, None]), 1)
            if use_cache and step < 4:
                past = reorder_self(layer_cache, parents)
            # Source mask, encoded memory and K/V are immutable within a source;
            # checked parents preserve owner forever, so no re-gather is needed.
    require(prefix.shape[1] == 6 and bool(prefix[:, -1].eq(2).all())
            and bool(scores.isfinite().all()), "incomplete constrained beam")
    # HF 4.31 BeamHypotheses divides by prefix length before EOS (BOS + four SID).
    # Its finalize() pops from an ascending stable sort, reversing exact ties.
    suffix = prefix[:, 1:].view(samples, BEAMS, 5).cpu().tolist()
    values = (scores / 5.).cpu().tolist()
    outputs = []
    for i in range(samples):
        order = sorted(range(BEAMS), key=lambda j: (values[i][j], j), reverse=True)
        outputs.append([(suffix[i][j], values[i][j]) for j in order])
    return outputs, dict(encoder_calls=1, source_count=samples, beam_expansion=BEAMS,
                         actual_source_ids=source_ids.cpu().tolist(),
                         actual_source_masks=source_mask.long().cpu().tolist(),
                         actual_source_positions=(source_mask.long().cumsum(1)-1).clamp_min(0).cpu().tolist(),
                         cross_cache=use_cache, self_cache=use_cache, ancestry=ancestry,
                         temperature_in_beam_search=None, length_denominator=5)


def candidates(tokenizer, result):
    rows = []
    for order, (ids, score) in enumerate(result):
        raw = tokenizer.decode(ids, skip_special_tokens=True)
        rows.append(dict(generation_order=order, generated_token_ids=ids, eos_position=4,
                         raw_decoded=raw, sequence_score=score,
                         sid="".join(tokenizer.convert_ids_to_tokens(ids[:4]))))
    return rows


@torch.no_grad()
def visibility_probe(model, sources, data):
    ids, mask = padded(sources)
    modified = ids.clone()
    sid_set = set(data.sid_ids.values())
    history_slot = max(i for i, token in enumerate(sources[1]) if token in sid_set)
    token = int(ids[1, history_slot])
    allowed = next(slot for slot in data.positions if token in slot)
    modified[1, history_slot] = next(value for value in allowed if value != token)
    padding = ids.masked_fill(~mask, data.positions[0][0])
    labels = [slot[0] for slot in data.positions]
    target = ids.new_tensor([[1, *labels]] * len(sources))
    altered_target = target.clone()
    altered_target[1, -1] = data.positions[-1][1]
    with torch.autocast("cuda", torch.bfloat16):
        encoding = model.encode(ids, mask)
        changed = model.encode(modified, mask)
        padded_encoding = model.encode(padding, mask)
        normal, _ = model.decode(target, encoding, mask)
        changed_history, _ = model.decode(target, changed, mask)
        future, _ = model.decode(altered_target, encoding, mask)
        padded_logits, _ = model.decode(target, padded_encoding, mask)
    result = dict(future_source_changes_first_token=float((encoding[1,0]-changed[1,0]).abs().max()),
                  changed_history_changes_early_decoder=float((normal[1,0]-changed_history[1,0]).abs().max()),
                  future_target_change_on_early=float((normal[1,:4]-future[1,:4]).abs().max()),
                  padding_change_on_encoder=float((padded_encoding-encoding).abs().max()),
                  padding_change_on_decoder=float((padded_logits-normal).abs().max()),
                  other_user_change=float((changed_history[0]-normal[0]).abs().max()),
                  source_edit_position=history_slot, source_edit_old=token,
                  source_edit_new=int(modified[1, history_slot]))
    require(result["future_source_changes_first_token"] > 0
            and result["changed_history_changes_early_decoder"] > 0
            and all(result[k] == 0 for k in ("future_target_change_on_early", "padding_change_on_encoder",
                                             "padding_change_on_decoder", "other_user_change")),
            f"real-model visibility audit failed: {result}")
    return result


@torch.no_grad()
def generation_probe(model, sources, data):
    right = padded(sources)
    left = padded(sources, left=True)
    def run(batch, cache=True):
        return beam(model, *batch, data.positions, use_cache=cache)[0]
    combined = run(right)
    variants = {"no_cache": run(right, False), "left_padding": run(left),
                "single": [run(padded([source]))[0] for source in sources]}

    checks = {}
    for kind, variant in variants.items():
        comparisons = []
        for before, after in zip(combined, variant, strict=True):
            a = {tuple(ids): score for ids, score in before}
            b = {tuple(ids): score for ids, score in after}
            common = set(a) & set(b)
            require(len(common) >= 18, f"beam cohort divergence: {kind}")
            drift = max(abs(a[k] - b[k]) for k in common)
            require(drift <= .06, f"beam score divergence: {kind}")
            # Near ties can change beam retention, so check divergence against
            # the final boundary and record the actual raw scores for review.
            comparisons.append(dict(common=len(common), max_abs_score_drift=drift,
                                    same_order=list(a) == list(b),
                                    baseline_last_gap=before[-2][1] - before[-1][1],
                                    alternative_last_gap=after[-2][1] - after[-1][1],
                                    baseline=before, alternative=after))
        checks[kind] = comparisons
    teacher_scores = []
    for i, pairs in enumerate(combined):
        targets = right[0].new_tensor([ids for ids, _ in pairs])
        decoder = torch.cat((torch.ones_like(targets[:, :1]), targets[:, :4]), 1)
        with torch.autocast("cuda", torch.bfloat16):
            enc = model.encode(right[0][i:i+1], right[1][i:i+1])
            logits, _ = model.decode(decoder, enc.expand(BEAMS, -1, -1), right[1][i:i+1].expand(BEAMS, -1))
        manual = logits.double().log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1).sum(1) / 5
        expected = manual.new_tensor([score for _, score in pairs])
        error = float((manual-expected).abs().max())
        require(error <= .06, "teacher-forced path score disagrees with beam scores")
        teacher_scores.append(dict(independent_scores=manual.tolist(), cached_scores=expected.tolist(), max_abs=error))
    return dict(paths=checks, teacher_scoring=teacher_scores,
                tolerances=dict(minimum_candidate_intersection=18, maximum_absolute_score_error=.06),
                memory=memory("batched_cache_probe"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=CONFIG, type=Path)
    ap.add_argument("--scope", choices=("preflight", "formal"), required=True)
    ap.add_argument("--source-commit", required=True)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--training", required=True, type=Path)
    ap.add_argument("--assignment", type=Path)
    ap.add_argument("--one-chunk", action="store_true")
    args = ap.parse_args()
    config = config_at(args.config)
    preflight = args.scope == "preflight"
    require(preflight == bool(args.assignment) and (preflight or not args.one_chunk), "scope/assignment mismatch")
    require(os.environ.get("BEAUTY_ED_SCOPE") == args.scope and os.environ.get("GRID_JOB_ID"),
            "generation requires the scoped independent runner")
    torch.set_num_threads(4)
    replay, rows, _ = read_replay(REPLAY, read_json(Path(config["evaluation_config"])))
    assignment = read_json(args.assignment) if preflight else list(range(len(rows)))
    require(not preflight or len(assignment) == config["preflight"]["users"], "unexpected preflight axis")
    complete = read_json(args.training / "complete.json")
    train_binding = complete["binding"]
    selected = args.training / complete["selected_file"]
    require(selected.parent == args.training and sha(selected) == complete["selected_sha256"]
            and complete["scope"] == args.scope and train_binding["config_sha"] == sha(args.config)
            and (preflight or train_binding["source_commit"] == args.source_commit), "training/selection drift")
    here = Path(__file__).resolve().parent
    training_source = here.parents[2] / train_binding["source_commit"] / "lc_rec" / here.name
    common_sources = {name: sha(here / name) for name in
                      ("model.py", "state.py", "data.py", "train.py", "train_config.py", "config.json")}
    require(all(sha(training_source / name) == value for name, value in common_sources.items()),
            "model, data or train source differs from the selected preflight realization")
    data = Data(config)
    require(data.sid_ids == replay["token_ids"]
            and data.tokenizer_identity == train_binding["tokenizer"]
            and data.asset_identity == train_binding["assets"]
            and list(data.test.inters) == [r["user_id"] for r in rows], "eval inputs differ from training or V2")
    sid_vocab = set(data.sid_ids.values())
    binding = dict(selection=complete["selected_sha256"], commit=args.source_commit, training=train_binding,
                   scope=args.scope, config_sha=sha(args.config), replay=replay["manifest_sha256"],
                   common_source_sha256=common_sources)
    runtime = dict(num_beams=BEAMS, decoder_start=1, forced_eos_at=4, eos=2, pad=0,
                   score="sum log_softmax over full vocab incl EOS / len(BOS+4SID), stable descending",
                   do_sample=False, use_cache=True, keep_cross_once_per_source=True,
                   torch=torch.__version__, gpu=os.environ["CUDA_VISIBLE_DEVICES"])

    def validate(row, idx, mode):
        verify_prediction(row, rows[idx], mode, sid_vocab, replay["manifest_sha256"])
        require(row["target_item_id"] == str(data.test.inters[row["user_id"]][-1]), "target mapping")
        for candidate in row["candidates"]:
            tokens = candidate["generated_token_ids"]
            require(len(tokens) == 5 and all(tokens[i] in data.positions[i] for i in range(4)),
                    "candidate leaves allowed SID position")

    tick = time.monotonic()
    with open_store(args.output, binding, assignment, config[args.scope]["chunk_users"]) as store:
        if store.completed is not None:
            event("already_complete", users=len(assignment))
            return
        prior = store.committed(validate)
        store.bind_runtime(runtime)
        model, model_identity = build(config, data.tokenizer, quantized=False)
        payload = torch.load(selected, map_location="cpu", weights_only=True)
        require(payload["binding"] == train_binding and payload["selection"] == complete["best"], "selection binding")
        load_exact(model, payload["trainable"])
        restored = digests(model, trainable=True)
        require(restored == {name: digest(value)
                             for name, value in payload["trainable"].items()}, "strict inference reload changed values")
        del payload
        model.eval()
        store.note(dict(load_seconds=time.monotonic()-tick, strict_trainable_sha256=restored,
                        model=model_identity, resumed_after_chunks=len(prior), runtime=runtime))
        timings = defaultdict(list)
        start = len(prior)
        max_chunk = start + 1 if args.one_chunk else len(store.ranges)
        for ordinal in range(start, max_chunk):
            with store.chunk(ordinal, validate) as write:
                for idx in store.ranges[ordinal]:
                    frozen = rows[idx]
                    user = frozen["user_id"]
                    history = data.test.inters[user]
                    target_id = str(history[-1])
                    raw = data.tokenizer(data.test[idx]["input_ids"])["input_ids"]
                    groups = [[data.sid_ids[s] for s in data.index[str(item)]] for item in history[:-1][-20:]]
                    history_mask, inputs = paired_inputs(raw, [1] * len(raw), groups, sid_vocab, frozen)
                    generated = {}
                    for mode, (ids, evidence) in inputs.items():
                        when = time.monotonic()
                        prediction, probe = beam(model, *padded([ids]), data.positions)
                        seconds = time.monotonic()-when
                        output = candidates(data.tokenizer, prediction[0])
                        evidence["actual_prefill"] = dict(
                            input_sha256=canonical_sha256(probe["actual_source_ids"][0]),
                            attention_mask_sha256=canonical_sha256(probe["actual_source_masks"][0]),
                            history_sid_mask_sha256=canonical_sha256(history_mask),
                            position_ids_sha256=canonical_sha256(probe["actual_source_positions"][0]),
                            cache_length=0, beam_expansion=BEAMS)
                        generated[mode] = dict(row_idx=idx, user_id=user, target_item_id=target_id,
                                               target=data.test[idx]["labels"], prompt_id=0,
                                               input_token_ids=ids, input_nonpadding_tokens=len(ids), candidates=output,
                                               sorted_generation_order=sorted(range(BEAMS), key=lambda j: output[j]["sequence_score"], reverse=True),
                                               relevance=[int(c["sid"] == frozen["target"]) for c in output],
                                               generation_seconds=seconds, original_callback_verified_all_tokens=True,
                                               shuffle=evidence)
                        timings[mode].append(dict(user=idx, length=len(ids), seconds=seconds))
                        if preflight:
                            generated[mode]["beam"] = probe
                    write(idx, generated)
            event("chunk", committed=ordinal+1, prior=start, memory=memory("beam_20"))
        if preflight and max_chunk == len(store.ranges):
            extremes = (min(assignment, key=lambda i: rows[i]["encoded_length"]),
                        max(assignment, key=lambda i: rows[i]["encoded_length"]))
            sources = [data.tokenizer(data.test[i]["input_ids"])["input_ids"] for i in extremes]
            audit = generation_probe(model, sources, data)
            audit["visibility"] = visibility_probe(model, sources, data)
            audit["user_indices"] = extremes
            event("generation_probe", **audit)
        store.note(dict(load_and_run_seconds=time.monotonic()-tick, strict_trainable_sha256=restored,
                        resumed_after_chunks=start, committed=max_chunk, timing=timings,
                        resource=memory("stage_end"), runtime=runtime, model=model_identity))
        if args.one_chunk:
            return
        distribution = store.committed(validate)
        summary = dict(scope=args.scope, status="PASS", assignment_sha256=canonical_sha256(assignment),
                       assigned_users=len(assignment), prediction_binding=binding, runtime=runtime,
                       timings=[d["totals"] for d in distribution], elapsed=time.monotonic()-tick,
                       resource=memory("generation_complete"))
        store.publish(summary, {c: dict(summary, condition=c) for c in CONDITIONS})
        verify_final(args.output, binding)


if __name__ == "__main__":
    main()
