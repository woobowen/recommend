"""Independent checks for the IPA objective and the emitted candidate records."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

import torch

from . import objective


METHOD_DEFINITIONS = {
    "PU": ("P", "U", False), "QU": ("Q", "U", False),
    "Beam-PU": ("P", "U", False), "Beam-QU": ("Q", "U", False),
    "PF": ("P", "F", False), "QF": ("Q", "F", False),
    "PLU": ("P", "U", True), "QLU": ("Q", "U", True),
}
POSITIONS = {"Normal": (), "S2": (2, 3), "S3a": (0, 1, 2), "S3b": (1, 2, 3), "S4": (0, 1, 2, 3)}


def oracle(candidates, target, valid, method):
    """Use exact fractions and direct prefix comparison as the CPU oracle."""
    kind, weighting, local = METHOD_DEFINITIONS[method]
    weights = (
        tuple(Fraction(value, 10) for value in (4, 3, 2, 1))
        if weighting == "F" else (Fraction(1, 4),) * 4
    )
    parts = []
    for candidate, in_catalog in zip(candidates, valid, strict=True):
        match = [
            candidate[j] == target[j] if kind == "P" else candidate[:j+1] == target[:j+1]
            for j in range(4)
        ]
        parts.append([weight if in_catalog and hit else Fraction(0)
                      for weight, hit in zip(weights, match, strict=True)])
    reward = [sum(candidate_parts) for candidate_parts in parts]
    if local:
        center = [sum(r[j] for r in parts) / len(candidates) for j in range(4)]
        coefficients = [[4 * (value - average) for value, average in zip(row, center, strict=True)]
                        for row in parts]
    else:
        average = sum(reward) / len(candidates)
        coefficients = [[value - average] * 4 for value in reward]
    return list(map(float, reward)), [list(map(float, values)) for values in coefficients]


def close(actual, expected, atol=2e-7):
    return torch.allclose(actual, torch.as_tensor(expected, dtype=actual.dtype), atol=atol, rtol=0)


def check_credit():
    target = (0, 0, 0, 0)
    sids = [target, (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0),
            (0, 0, 0, 1), (1, 1, 1, 1), (0, 0, 0, 2)]
    catalog = set(sids[:-1])
    count = 0
    for group in itertools.product(sids, repeat=3):
        valid = [candidate in catalog for candidate in group]
        exact = [candidate == target for candidate in group]
        results = {}
        for name in METHOD_DEFINITIONS:
            reward, coefficients, validity, hits = objective.credit(
                torch.tensor(group), torch.tensor(target), catalog, objective.METHODS[name]
            )
            expected_reward, expected_coefficients = oracle(group, target, valid, name)
            assert close(reward, expected_reward), (name, group, reward)
            assert close(coefficients, expected_coefficients), (name, group, coefficients)
            assert validity.tolist() == valid and hits.tolist() == exact
            results[name] = coefficients
            count += 1
        qu, qlu = results["QU"], results["QLU"]
        assert bool(qu.eq(0).all()) == bool(qlu.eq(0).all())
        assert close(qlu[:, 3], [hit - sum(exact) / len(exact) for hit in exact])
    example = torch.tensor([sids[1], sids[2]])
    inputs = (example, torch.tensor(target), catalog)
    _, global_coeff, *_ = objective.credit(*inputs, objective.METHODS["PU"])
    _, local_coeff, *_ = objective.credit(*inputs, objective.METHODS["PLU"])
    assert bool(global_coeff.eq(0).all()) and not bool(local_coeff.eq(0).all())
    return count


def check_gradient():
    rng = torch.Generator().manual_seed(321)
    batch, group, actions = 3, 20, 7
    rows = batch * group

    def distribution():
        return torch.randn(rows, actions, dtype=torch.float64, generator=rng, requires_grad=True)

    current_logits, reference_logits = [distribution() for _ in range(4)], [distribution() for _ in range(4)]
    old = (torch.randn(rows, 4, dtype=torch.float64, generator=rng) - 2).requires_grad_()
    raw_credit = torch.randn(batch, group, 4, dtype=torch.float64, generator=rng)
    coeff = (raw_credit - raw_credit.mean(dim=1, keepdim=True)).flatten(0, 1).requires_grad_()
    selected = [torch.randint(actions, (rows,), generator=rng) for _ in range(4)]
    current = [values.log_softmax(-1) for values in current_logits]
    ref = [values.log_softmax(-1) for values in reference_logits]
    picked = torch.stack([current[j][torch.arange(rows), selected[j]] for j in range(4)], dim=-1)
    ratio = (picked - old.detach()).exp()
    advantage = coeff.detach()
    selected_ratio = torch.where(
        (advantage > 0) & (ratio > 1.2), 1.2,
        torch.where((advantage <= 0) & (ratio < 0.8), 0.8, ratio)
    )
    expected_actor = -(selected_ratio * advantage).mean()
    expected_kl = sum(torch.nn.functional.kl_div(
        fixed.detach(), active.exp(), reduction="sum"
    ) for active, fixed in zip(current, ref, strict=True)) / (rows * 4)

    actual_actor, actual_kl = 0., 0.
    for start in range(0, rows, 5):
        piece = slice(start, start + 5)
        actor, kl, detached_ratio = objective.candidate_terms(
            [d[piece] for d in current], [d[piece] for d in ref], [idx[piece] for idx in selected],
            old[piece], coeff[piece], 0.2,
        )
        actual_actor += actor / (rows * 4)
        actual_kl += kl / (rows * 4)
        assert torch.equal(detached_ratio, ratio[piece]) and not detached_ratio.requires_grad
    assert close(actual_actor, expected_actor.detach(), 1e-13)
    assert close(actual_kl, expected_kl.detach(), 1e-13)
    expected = torch.autograd.grad(expected_actor + 0.04 * expected_kl, current_logits, retain_graph=True)
    actual = torch.autograd.grad(actual_actor + 0.04 * actual_kl,
                                 current_logits + reference_logits + [old, coeff], allow_unused=True)
    assert all(close(a, b, 1e-13) for a, b in zip(actual[:4], expected, strict=True))
    assert all(grad is None for grad in actual[4:])


class TinyPolicy:
    supports = tuple(torch.tensor([10 + i * 2, 11 + i * 2]) for i in range(4))

    @staticmethod
    def distribution(depth, prefix):
        logit = (sum(prefix) % 7 - 3) * (depth + 1) * 0.11 + 0.07
        return torch.tensor([logit, -2 * logit])

    def action_logits(self, row, prefixes):
        sequences = prefixes.tolist()
        return [
            torch.stack([self.distribution(i, seq[:i]) for seq in sequences])
            for i in range(min(4, prefixes.shape[1] + 1))
        ]


def check_beam():
    route = TinyPolicy()
    sids, logp = objective.beam(route, None, 2)
    expected = [((), [])]
    for depth, support in enumerate(route.supports):
        grown = []
        for prefix, path in expected:
            scores = route.distribution(depth, prefix).log_softmax(0).tolist()
            for action, score in zip(support.tolist(), scores, strict=True):
                grown.append((prefix + (action,), path + [score]))
        expected = sorted(grown, key=lambda x: sum(x[1]), reverse=True)[:2]
    assert sids.tolist() == [list(sid) for sid, _ in expected]
    assert close(logp, [scores for _, scores in expected])
    assert not logp.requires_grad
    return {"sids": sids.tolist(), "old_logp": logp.tolist()}


def read_records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_catalog(path):
    if path is None:
        return None
    data = json.loads(path.read_text())
    if "sids" in data:
        rows = [(None, sid) for sid in data["sids"]]
    else:
        rows = [("".join(symbols), sid) for _item, symbols, sid in data["items"]]
    return {tuple(sid) for _, sid in rows}, Counter(symbols for symbols, _ in rows)


def check_candidate_records(output, catalog):
    info = json.loads((output / "effective.json").read_text())
    method, group_size, batch = info["method"], info["group"], info["batch"]
    candidates = read_records(output / "candidates.jsonl")
    updates = read_records(output / "updates.jsonl")
    raw_groups = Counter()
    total_counts = {}
    for row in candidates:
        proposed, target, valid = row["candidates"], row["target"], row["valid"]
        assert len(proposed) == len(valid) == len(row["old_logp"]) == group_size
        assert len(target) == 4 and all(len(sid) == 4 for sid in proposed)
        assert all(len(scores) == 4 and all(map(math.isfinite, scores)) for scores in row["old_logp"])
        exact = [sid == target for sid in proposed]
        assert exact == row["exact"] and all(v or not e for e, v in zip(exact, valid, strict=True))
        if catalog is not None:
            assert tuple(target) in catalog[0]
            assert valid == [tuple(sid) in catalog[0] for sid in proposed]
        reward, coeff = oracle(proposed, target, valid, method)
        assert close(torch.tensor(row["reward"]), reward)
        assert close(torch.tensor(row["actor_coefficients"]), coeff)
        if method.startswith("Beam-"):
            assert len({tuple(sid) for sid in proposed}) == group_size
        raw_groups[row["step"]] += 1
        counts = total_counts.setdefault(row["step"], Counter())
        counts.update(exact=sum(exact), valid=sum(valid), duplicates=len(proposed) - len(set(map(tuple, proposed))),
                      zero_coefficient_groups=int(not any(map(any, coeff))))
    for step in updates:
        assert raw_groups[step["step"]] == batch
        assert all(step[key] == value for key, value in total_counts[step["step"]].items())
        assert step["max_abs_ratio_delta"] <= info["replay_ratio_tolerance"]
    assert len(updates) == info["updates"] and len(candidates) == len(updates) * batch
    return {"config": info["unit"], "method": method, "updates": len(updates), "groups": len(candidates),
            "catalog_membership_checked": catalog is not None}


def permute(condition, key, occurrence, llama):
    if condition == "Normal":
        return list(range(4))
    active = POSITIONS[condition]
    choices = list(itertools.permutations(active))
    if llama:
        limit = (1 << 256) // len(choices) * len(choices)
        for counter in itertools.count():
            values = ["GRID-LETTER-SHUFFLE-V2", 42, len(active), key, occurrence, counter]
            payload = json.dumps(values, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
            value = int.from_bytes(hashlib.sha256(payload).digest(), "big")
            if value < limit:
                break
    else:
        dataset, user = key
        rule = {"S2": "keep2_shuffle_suffix", "S3b": "keep1_shuffle_suffix",
                "S3a": "shuffle_3", "S4": "shuffle_4"}[condition]
        value = int.from_bytes(hashlib.sha256(f"2026|{dataset}|{user}|{occurrence}|{rule}".encode()).digest(), "big")
    result = list(range(4))
    for position, original in zip(active, choices[value % len(choices)], strict=True):
        result[position] = original
    return result


def grid_metrics(row):
    rel = [sid == row["target_sid"] for sid in row["candidate_sid"]]
    metrics = {}
    for k in (5, 10):
        rank = row["topk_indices"][str(k)]
        assert len(rank) == len(set(rank)) == k
        assert sorted(row["scores"], reverse=True)[:k] == [row["scores"][i] for i in rank]
        dcg = sum(rel[i] / math.log2(j + 2) for j, i in enumerate(rank))
        ideal_dcg = sum(1 / math.log2(j + 2) for j in range(min(k, sum(rel))))
        metrics.update({
            f"recall@{k}": sum(rel[i] for i in rank) / max(min(sum(rel), k), 1),
            f"ndcg@{k}": dcg / (ideal_dcg or 1),
        })
    return metrics


def llama_metrics(row, collision_counts):
    decoded = sorted(row["candidates"], key=lambda c: -c["sequence_score"])
    assert [c["generation_order"] for c in decoded] == row["sorted_generation_order"]
    target = row["target"]
    rel = [candidate["sid"] == target for candidate in decoded]
    assert rel == row["relevance"]
    first = rel.index(True) + 1 if any(rel) else math.inf
    metrics = {"hit@1": float(first == 1)}
    for k in (5, 10, 20):
        metrics.update({
            f"hit@{k}": float(first <= k),
            f"ndcg@{k}": sum(hit / math.log2(j + 2) for j, hit in enumerate(rel[:k])),
            f"mrr@{k}": 1 / first if first <= k else 0.,
        })
        if collision_counts is not None:
            target_size = collision_counts[target]
            assert target_size == row["target_group_size"]
            before = sum(collision_counts.get(d["sid"], 1) for d in decoded[:int(first)-1]) if any(rel) else k
            effective = max(0, min(k - before, target_size))
            metrics[f"ItemHit@{k}"] = effective / target_size
            metrics[f"ItemNDCG@{k}"] = sum(1 / math.log2(before + j + 2) for j in range(effective)) / target_size
    return metrics


def check_evaluations(output, catalog):
    info = json.loads((output / "effective.json").read_text())
    llama = info["route"] == "llama"
    conditions = json.loads((output / "evaluation.json").read_text())
    normal = json.loads((output / "validation.json").read_text())
    assert set(conditions) == set(POSITIONS) and set(normal) == {"Normal"}
    if info["evaluation_rows"] == info["validation_rows"]:
        common_keys = {"hit@5", "ndcg@5", "users"} if llama else {"recall@5", "ndcg@5", "users"}
        assert all(normal["Normal"][k] == conditions["Normal"][k] for k in common_keys)
    axis = {}
    checked = 0
    for condition in POSITIONS:
        path = output / "evaluation" / (condition + "/predictions.jsonl" if llama else condition + ".jsonl")
        rows = read_records(path)
        assert len(rows) == conditions[condition]["users"] == info["evaluation_rows"]
        sums = Counter()
        for row in rows:
            if llama:
                assert len(row["candidates"]) == 20
                identity = row["user_id"], row["history_item_ids"], row["target_item_id"], row["target"]
                original = row["input_token_ids"].copy()
                for n, item in enumerate(row["shuffle"]["groups"]):
                    p = permute(condition, row["row_idx"], n, llama=True)
                    assert p == item["permutation"]
                    assert [row["input_token_ids"][i] for i in item["positions"]] == [item["original_ids"][j] for j in p]
                    for position, token in zip(item["positions"], item["original_ids"], strict=True):
                        original[position] = token
                identity += (original, row["attention_mask"])
                restated = llama_metrics(row, catalog[1] if catalog is not None else None)
            else:
                assert len(row["candidate_sid"]) == 10
                identity = row["user_id"], row["history_items"], row["target_item"], row["target_sid"]
                if condition == "Normal":
                    assert row["shuffle_source_positions"] is None
                else:
                    key = info["dataset"].lower(), row["user_id"]
                    expected = [permute(condition, key, n, llama=False) for n in range(len(row["history_items"]))]
                    assert expected == row["shuffle_source_positions"]
                if catalog is not None:
                    assert row["catalog_valid"] == [tuple(sid) in catalog[0] for sid in row["candidate_sid"]]
                restated = grid_metrics(row)
            if condition == "Normal":
                axis[row["user_id"]] = identity
            else:
                assert axis[row["user_id"]] == identity
            for metric, value in restated.items():
                assert math.isclose(row["metrics"][metric], value, rel_tol=0, abs_tol=2e-7)
                sums[metric] += value
            checked += 1
        for metric, value in sums.items():
            assert math.isclose(conditions[condition][metric], value / len(rows), rel_tol=0, abs_tol=2e-7)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method_outputs", type=Path, nargs="*", help="Optional completed per-method output directories.")
    parser.add_argument("--catalog", type=Path, help="Frozen complete SID JSON for the selected output directories.")
    parser.add_argument("--with-evaluations", action="store_true")
    args = parser.parse_args()
    catalog = read_catalog(args.catalog)
    count = check_credit()
    check_gradient()
    result = {
        "objective_sha256": hashlib.sha256(Path(objective.__file__).read_bytes()).hexdigest(),
        "independent_method_applications": count,
        "chunked_actor_and_kl_gradient_absolute_tolerance": 1e-13,
        "beam": check_beam(),
        "candidate_records_checked": [check_candidate_records(path, catalog) for path in args.method_outputs],
        "evaluation_user_conditions_checked": sum(check_evaluations(path, catalog) for path in args.method_outputs)
        if args.with_evaluations else 0,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
