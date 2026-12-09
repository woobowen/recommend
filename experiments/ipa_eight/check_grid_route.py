"""CPU checks of GRID B0 compatibility, causal layout, replay and native evaluation."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import torch

from .grid_route import HERE, Route, e_grid


@torch.no_grad()
def route_checks(route, rows):
    with route.policy():
        generator = torch.Generator(device=route.device).manual_seed(route.seed)
        profiles = []
        for row in rows:
            ids, old = route.sample(row, 10, generator)
            logits = route.action_logits(row, ids)
            replay = torch.stack([dist.float().log_softmax(-1).gather(1, ids[:, i:i + 1])[:, 0]
                                  for i, dist in enumerate(logits)], dim=1)
            torch.testing.assert_close(old, replay, atol=1e-4, rtol=1e-5)
            other_item = (row.item + 1) % route.sid.size(1)
            for original, changed in zip(logits, route.action_logits(replace(row, item=other_item), ids)):
                torch.testing.assert_close(original, changed, atol=0, rtol=0)
            later = ids.clone()
            later[:, 2] = (later[:, 2] + 1) % 256
            later_logits = route.action_logits(row, later)
            for original, changed in zip(logits[:3], later_logits[:3]):
                torch.testing.assert_close(original, changed, atol=1e-5, rtol=1e-5)
            target = torch.tensor([route.target(row)], device=route.device)
            targets_logits = route.action_logits(row, target)
            independent_ce = sum(torch.nn.functional.cross_entropy(values, target[:, i])
                                 for i, values in enumerate(targets_logits))
            native_gold = route.gold(row)
            torch.testing.assert_close(native_gold, independent_ce, atol=1e-4, rtol=1e-5)
            with route.reference():
                reference = route.action_logits(row, ids)
            for original, frozen in zip(logits, reference):
                torch.testing.assert_close(original, frozen, atol=0, rtol=0)
            profiles.append({
                "user": row.uid,
                "history_items": len(row.history),
                "replay_max_error": float((old - replay).abs().max()),
                "different_target_logit_delta": 0,
                "earlier_prefix_logit_delta": max(float((a - b).abs().max()) for a, b in zip(logits[:3], later_logits[:3])),
                "native_gold_ce_sum": float(native_gold), "candidate_prefix_gold_ce_sum": float(independent_ce),
            })
        row = rows[-1]
        mask, tokens, uid = route._history_inputs(row)
        later_tokens = tokens.clone()
        later_tokens[0, 1] = (later_tokens[0, 1] + 1) % 256
        model = route.model
        framework = route.config["framework"]
        if framework == "decoder":
            if model.decoder.block[0].layer[0].SelfAttention.is_decoder is not True or len(model.decoder.block[0].layer) != 2:
                raise AssertionError("Expected the native decoder-only self-attention and FF layers")
            cached = model.generate(mask, tokens, uid)
            uncached = model.generate(mask, tokens, uid, use_cache=False)
            torch.testing.assert_close(cached[0], uncached[0], atol=0, rtol=0)
            torch.testing.assert_close(cached[1], uncached[1], atol=1e-7, rtol=1e-4)
            shape = {"decoder_layers": len(model.decoder.block), "cross_attention": False, "cached_native_beam_exact_sid": True}
        else:
            encoder = model.encoder.encoder.encoder
            stack = model.decoder.decoder
            if not hasattr(stack.block[0].layer[1], "EncDecAttention"):
                raise AssertionError("Expected native cross-attention for GRID ED")
            hidden = model.encoder_forward_pass(mask, tokens, uid)[0]
            changed = model.encoder_forward_pass(mask, later_tokens, uid)[0]
            first_delta = float((hidden[:, 0] - changed[:, 0]).abs().max())
            if framework == "causal-ed":
                torch.testing.assert_close(hidden[:, 0], changed[:, 0], atol=1e-6, rtol=1e-6)
            elif first_delta <= 1e-6:
                raise AssertionError("Bidirectional encoder state did not see a changed later token")
            if float((hidden[:, 1] - changed[:, 1]).abs().max()) <= 1e-5:
                raise AssertionError("Token change had no effect on own encoder representation")
            shape = {"encoder_layers": len(encoder.block), "decoder_layers": len(stack.block),
                     "cross_attention": True, "first_position_delta_from_second_token": first_delta}
    return profiles, shape


def write(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-test-input-count", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    unit = json.loads((HERE / "grid_units.json").read_text())[args.unit]
    route = Route({**unit, "device": "cpu", "shuffle_seed": 2026})
    elapsed_load = time.monotonic() - start
    rows = sorted(route.train_rows(), key=route.history_length)
    picked = [rows[0], rows[len(rows) // 2], rows[-1]]
    result = {
        "unit": args.unit, "identity": route.identity, "load_seconds": elapsed_load,
        "forward": None, "architecture": None, "checks": None,
    }
    write(args.output / "catalog.json", {
        "dataset": route.identity["dataset"], "sid_sha256": route.identity["semantic_ids"]["sha256"],
        "columns": "four codes in item index order", "sids": route.sid.T.tolist(),
    })
    result["forward"], result["architecture"] = route_checks(route, picked)
    result["validation"] = route.evaluate("validation", tuple(e_grid.CONDITIONS), 3, args.output / "evaluation")
    result["checks"] = route.audit()
    if args.check_test_input_count:
        result["test_input_rows"] = sum(1 for _ in route._interaction_rows("test"))
        expected = route.identity["published_test_users"]
        if expected is not None and result["test_input_rows"] != expected:
            raise AssertionError(f"Unexpected test split cardinality: {result['test_input_rows']} != {expected}")
    result["elapsed_seconds"] = time.monotonic() - start
    write(args.output / "check.json", result)


if __name__ == "__main__":
    main()
