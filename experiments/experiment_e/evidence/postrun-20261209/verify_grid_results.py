"""Independently audit saved GRID-E candidates, source axes and updates on CPU."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations, zip_longest
import json
import math
from pathlib import Path
import statistics
import struct

CONDITIONS = {"Normal": None, "S2": (2, 2), "S3a": (3, None),
              "S3b": (3, 1), "S4": (4, None)}
TRAIN_COUNTS = ("groups", "hit", "any", "mixed", "zero", "one", "invalid", "duplicates")
TRAIN_VALUES = ("actor", "kl", "gold", "total_loss", "learning_rate",
                "gradient_norm_preclip", "max_abs_ratio_delta", "wall_sec")

def records(path):
    with path.open() as stream:
        yield from map(json.loads, stream)

def read(path):
    return json.loads(path.read_bytes())

def permutation_spec(condition):
    count, fixed = CONDITIONS[condition]
    if fixed is None:
        orders = [order + tuple(range(count, 4)) for order in permutations(range(count))]
        key = f"shuffle_{count}"
    else:
        orders = [tuple(range(fixed)) + order for order in permutations(range(fixed, 4))]
        key = f"keep{fixed}_shuffle_suffix"
    return orders, key

def condition_metrics(path, axis, item_sids, catalog, condition, official):
    hits = Counter()
    counts = Counter()
    expected_discount = {i: 1 / math.log2(i + 2) for i in range(10)}
    rank_values = {name: [] for name in official if "@" in name}
    seen_users = set()
    counts["invalid_candidates"] = counts["duplicate_candidates"] = 0
    if condition != "Normal":
        orders, key = permutation_spec(condition)
    for candidate, expected in zip_longest(records(path), axis):
        assert candidate is not None and expected is not None, (path, "row count")
        uid, history, target = expected
        counts["rows"] += 1
        assert uid not in seen_users, (path, "duplicate user", uid)
        seen_users.add(uid)
        assert (candidate["user_id"], candidate["history_items"], candidate["target_item"]) == (
            uid, history, target), (path, "source-axis mismatch", uid)
        gold = item_sids[target]
        assert tuple(candidate["target_sid"]) == gold, (path, "target SID", uid)
        raw_sids = list(map(tuple, candidate["candidate_sid"]))
        assert len(raw_sids) == 10 and all(len(sid) == 4 for sid in raw_sids)
        scores = candidate["scores"]
        assert len(scores) == 10 and all(math.isfinite(s) and s >= 0 for s in scores)
        assert [struct.pack("<f", s).hex() for s in scores] == candidate["scores_f32le_hex"]
        valid = [sid in catalog for sid in raw_sids]
        assert valid == candidate["catalog_valid"]
        counts["invalid_candidates"] += valid.count(False)
        counts["duplicate_candidates"] += len(raw_sids) - len(set(raw_sids))
        counts["rows_with_duplicate"] += int(len(raw_sids) != len(set(raw_sids)))
        counts["rows_with_tied_scores"] += int(len(set(scores)) != 10)
        counts["relevant_candidate_occurrences"] += raw_sids.count(gold)
        counts["rows_with_duplicate_gold"] += int(raw_sids.count(gold) > 1)
        ordered = sorted(scores, reverse=True)
        counts["rows_with_tie_at_5_boundary"] += int(ordered[4] == ordered[5])
        if condition == "Normal":
            assert candidate["shuffle_source_positions"] is None
        else:
            recorded = candidate["shuffle_source_positions"]
            assert len(recorded) == len(history)
            for position, observed in enumerate(recorded):
                value = int.from_bytes(sha256(f"2026|beauty|{uid}|{position}|{key}".encode()).digest(), "big")
                assert tuple(observed) == orders[value % len(orders)], (path, "permutation", uid, position)
                counts["shuffled_history_items"] += int(observed != [0, 1, 2, 3])
        for k in (5, 10):
            top = candidate["topk_indices"][str(k)]
            assert len(set(top)) == k and all(0 <= i < 10 for i in top)
            assert [scores[i] for i in top] == ordered[:k], (path, "rank order", uid, k)
            match = [rank for rank, i in enumerate(top) if raw_sids[i] == gold]
            possible = min(raw_sids.count(gold), k)
            recall = len(match) / max(1, possible)
            ideal = math.fsum(expected_discount[i] for i in range(possible))
            ndcg = math.fsum(expected_discount[i] for i in match) / (ideal or 1)
            hits[f"rows_hit_at_{k}"] += int(bool(match))
            for name, metric in ((f"recall@{k}", recall), (f"ndcg@{k}", ndcg)):
                assert abs(candidate["metrics"][name] - metric) < 2e-7, (path, uid, name)
                rank_values[name].append(metric)
    denominator = counts["rows"]
    assert denominator == official["users"], (path, denominator, official["users"])
    metrics = {name: math.fsum(values) / denominator for name, values in rank_values.items()}
    assert all(abs(metrics[name] - official[name]) < 2e-7 for name in metrics)
    return {"recomputed": metrics, "server": official, "coverage": dict(counts | hits),
            "candidate_occurrences": denominator * 10}

def scalar_summary(values):
    return {"min": min(values), "median": statistics.median(values), "max": max(values),
            "last": values[-1], "mean": statistics.fmean(values)}

def blocks_for(updates, start, end, group):
    block = updates[start - 1:end]
    counts = {name: sum(row[name] for row in block) for name in TRAIN_COUNTS}
    return {"steps": [start, end], **counts,
            "mixed_group_fraction": counts["mixed"] / counts["groups"],
            "exact_hit_fraction": counts["hit"] / (counts["groups"] * group),
            "all_zero_group_fraction": counts["zero"] / counts["groups"],
            "invalid_fraction": counts["invalid"] / (counts["groups"] * group),
            "duplicate_fraction": counts["duplicates"] / (counts["groups"] * group)}

def training(train, source, catalog, item_sids):
    effective = read(train / "effective.json")
    identity = read(train / "identity.json")
    actual = list(records(train / "updates.jsonl"))
    schedule = identity["schedule"]
    assert effective["mode"] == "formal" and effective["seed"] == effective["candidate_seed"] == 42
    assert effective["updates"] == len(actual) == 600 and effective["batch"] == 16
    assert len(schedule) == len(set(schedule)) == len(source) == 9600
    assert sha256(json.dumps(schedule, separators=(",", ":")).encode()).hexdigest() == (
        read(train / "training_started.json")["schedule_sha256"])
    assert set(schedule) == set(source)
    assert len(identity["trainable"]) == 127
    assert identity["assets"]["trainable_parameters"] == 13128064
    audit = read(train / "route_audit.json")
    assert audit["reference_start_sha256"] == audit["reference_end_sha256"] and audit["reference_eval_mode"]
    assert audit["reference_grad_tensors"] == audit["reference_trainable_parameters"] == 0
    start = read(train / "training_started.json")["unix"]
    for s, row in enumerate(actual, 1):
        assert row["step"] == s and row["groups"] == row["gold_weight"] == 16
        assert row["candidates_per_group"] == effective["group"] == 10
        assert row["training_row_indices"] == schedule[(s - 1) * 16:s * 16]
        assert row["history_lengths"] == [len(source[i][1]) for i in row["training_row_indices"]]
        assert row["mixed"] + row["one"] + row["zero"] == 16
        assert row["any"] == row["mixed"] + row["one"]
        assert row["any"] <= row["hit"] <= 10 * row["any"]
        assert all(math.isfinite(row[name]) for name in TRAIN_VALUES)
        assert row["wall_sec"] > 0 and row["end_unix"] > start
        start = row["end_unix"]
        assert row["parameter_tensors_with_grad"] == 127 and row["optimizer_state_B"] == 105025020
        assert row["learning_rate"] == effective["lr"] * min(1, s / effective["warmup"])
        total = row["actor"] + effective["beta"] * row["kl"] + effective["lambda_ntp"] * row["gold"]
        assert math.isclose(row["total_loss"], total, abs_tol=2e-9), (s, row["total_loss"], total)
    diagnostics = Counter()
    diagnostic_keys = set()
    for row in records(train / "candidates.jsonl"):
        step, slot, rowid = (row[k] for k in ("step", "slot", "row"))
        assert actual[step - 1]["training_row_indices"][slot] == rowid
        uid, history, target = source[rowid]
        assert row["source_row"] == {"user_id": uid, "history_items": history, "target_item": target}
        assert tuple(row["target"]) == item_sids[target] and row["history_length"] == len(history)
        sids = list(map(tuple, row["candidates"]))
        assert len(sids) == 10 and all(len(sid) == 4 and all(0 <= c < 256 for c in sid) for sid in sids)
        assert all(len(vec) == 4 and all(math.isfinite(n) and n <= 0 for n in vec) for vec in row["old_logp"])
        assert len(row["old_logp"]) == 10
        valid = [sid in catalog for sid in sids]
        assert valid == row["valid"]
        reward = [int(sid == item_sids[target] and ok) for sid, ok in zip(sids, valid)]
        assert reward == row["reward"]
        advantage = [r - statistics.fmean(reward) for r in reward]
        assert len(row["advantages"]) == 10 and all(abs(x - y) < 1e-7 for x, y in zip(advantage, row["advantages"]))
        diagnostic_keys.add((step, slot))
        diagnostics["candidate_hits"] += sum(reward)
        diagnostics["mixed_groups"] += int(0 < sum(reward) < 10)
    assert diagnostic_keys == {(s, slot) for s in range(1, 601) for slot in range(2)}
    group_losses = list(records(train / "group_losses.jsonl"))
    assert len(group_losses) == len(diagnostic_keys)
    assert all(all(math.isfinite(row[name]) for name in ("actor_mean", "kl_mean", "gold_ntp", "max_abs_ratio_delta"))
               for row in group_losses)
    return {"totals": blocks_for(actual, 1, 600, 10),
            "blocks": [blocks_for(actual, start, start + 99, 10) for start in range(1, 601, 100)],
            "metrics": {key: scalar_summary([row[key] for row in actual]) for key in TRAIN_VALUES},
            "last": {key: actual[-1][key] for key in (*TRAIN_COUNTS, *TRAIN_VALUES)},
            "recorded_candidate_trace": {"groups": len(diagnostic_keys), **diagnostics},
            "total_update_wall_seconds": math.fsum(row["wall_sec"] for row in actual)}

def check_stage_settings(grid, src, validations, checkpoints, assets):
    train = grid / "train"
    effective = read(train / "effective.json")
    expected = read(src / "grid.json")
    expected["assets"] = read(src / expected.pop("asset_file"))
    del expected["validation_axis_file"]
    formal = expected.pop("formal")
    for name in ("probe", "capacity", "joint-check", "dual-check"):
        del expected[name]
    expect_axis = src / "validation-grid.json"
    expected.update(formal, mode="formal", validation_axis=read(expect_axis)["rows"],
                    validation_axis_sha256=sha256(expect_axis.read_bytes()).hexdigest())
    assert expected == effective
    assert validations == effective["validation_axis"]
    actual_best = read(grid / "selected.json")
    state = read(grid / "status.json")
    eval_config = read(grid / "evaluation/effective.json")
    best = max((read(train / f"validation-{step:06d}/metrics.json")["Normal"]["recall@5"], -step)
               for step in range(100, 601, 100))
    assert actual_best["best"]["step"] == -best[1] == 200 and actual_best["best"]["score"] == best[0]
    assert state["best"] == actual_best["best"]
    assert state["step_at_boundary"] == state["target_steps"] == 600 and state["exit_code"] == 0
    assert state["event"] == "route_completed"
    assert eval_config["mode"] == "formal" and eval_config["split"] == "test" and eval_config["limit"] is None
    assert eval_config["conditions"] == list(CONDITIONS)
    for label in ("best", "last"):
        bound = state[label]
        saved = checkpoints[bound["step"]]
        assert saved["sha256"] == bound["sha256"] and saved["path"] == bound["checkpoint"]
        assert saved["trainable_tensors"] == saved["changed_tensors_from_B0"] == 127
        assert saved["optimizer_step_set"] == [bound["step"]]
    assert eval_config["step"] == actual_best["best"]["step"]
    assert eval_config["checkpoint"] == actual_best["best"]["checkpoint"]
    assert assets == read(train / "identity.json")["assets"]["verified_files"]
    return {"best": actual_best["best"], "last": state["last"], "stage_wall_seconds": state["stage_wall_seconds"],
            "completion_unix": state["unix"], "source_checkpoint": checkpoints[200]["b0_sha256"],
            "training_config_sha256": sha256((train / "effective.json").read_bytes()).hexdigest(),
            "checkpoint_cpu_audit": checkpoints}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="directory containing grid-input-extract.jsonl and output/grid")
    parser.add_argument("frozen_source", type=Path, help="directory containing the frozen GRID configuration and axis")
    args = parser.parse_args()
    grid = args.snapshot / "output/grid"
    paths = iter(records(args.snapshot / "grid-input-extract.jsonl"))
    item_sids = list(map(tuple, next(paths)["value"]["item_to_sid"]))
    catalog = set(item_sids)
    assert len(catalog) == len(item_sids) == 12101
    sources = next(paths)["value"]
    val_manifest = next(paths)["value"]
    validation = [[row[k] for k in ("user_id", "history_items", "target_item")] for row in val_manifest]
    test, source, checkpoint = [], {}, {}
    for entry in paths:
        kind, value = entry["kind"], entry["value"]
        if kind == "test":
            test.append(value)
        elif kind == "train":
            ix, *row = value
            assert ix not in source
            source[ix] = row
        elif kind == "checkpoint":
            checkpoint[value["step"]] = value
        else:
            raise ValueError(kind)
    assert len(test) == 22363 and len(validation) == 512
    keyed = lambda row: (row[0], tuple(row[1]), row[2])
    train_keys = {keyed(row) for row in source.values()}
    test_keys = {keyed(row) for row in test}
    validation_keys = {keyed(row) for row in validation}
    assert not train_keys & test_keys and not train_keys & validation_keys and not validation_keys & test_keys
    state = check_stage_settings(grid, args.frozen_source, val_manifest, checkpoint, sources)
    official = read(grid / "evaluation/summary.json")
    conditions = {condition: condition_metrics(grid / "evaluation" / f"{condition}.jsonl",
                   test, item_sids, catalog, condition, official[condition]) for condition in CONDITIONS}
    val = {}
    for step in range(100, 601, 100):
        path = grid / "train" / f"validation-{step:06d}"
        val[step] = condition_metrics(path / "Normal.jsonl", validation, item_sids, catalog, "Normal",
                                      read(path / "metrics.json")["Normal"])
    print(json.dumps({"audit": state, "catalog": {"items": len(item_sids), "unique_sids": len(catalog)},
                      "data": {"train_exact_record_overlap_with_validation": 0,
                               "train_exact_record_overlap_with_test": 0,
                               "validation_exact_record_overlap_with_test": 0,
                               "consumed_train_rows": len(source), "train_distinct_record_keys": len(train_keys),
                               "test_rows": len(test), "validation_rows": len(validation),
                               "verified_shards": len(sources)},
                      "training": training(grid / "train", source, catalog, item_sids),
                      "validation": val, "conditions": conditions}, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
