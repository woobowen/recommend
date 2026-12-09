"""Independent CPU review of the unreduced GRID-E server outputs."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import islice, permutations
import json
import math
import os
from pathlib import Path
import struct

CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")
B0_CHECKPOINT = "177e56c9cb45cf7cbd6afa98ad3db7c64a99ac9505cd002fad4d68a57879478c"
SID_SHA = "d41adcfb22a9a47d5e0424c068f4c74f33cc9fdbaf5db08540fbfa0e3d720e18"
RELEASE = "7fee441bcebc86be64caefa5a2699420b30611c7"
DISCOUNT = [1 / math.log2(position + 2) for position in range(10)]


def document(path):
    return json.loads(path.read_bytes())


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def lines(path):
    with path.open("rb") as stream:
        for raw in stream:
            yield json.loads(raw)


def source_rows(data, split, tensorflow):
    """Read historical TFRecords and mirror the frozen one-worker size order."""
    shards = sorted((data / split).glob("*.tfrecord.gz"))
    assert shards, split
    shards.sort(key=lambda path: path.stat().st_size, reverse=True)
    options = tensorflow.io.TFRecordOptions(compression_type="GZIP")
    for shard in shards:
        records = tensorflow.compat.v1.io.tf_record_iterator(str(shard), options=options)
        for raw in records:
            values = tensorflow.train.Example.FromString(raw).features.feature
            uid, = values["user_id"].int64_list.value
            yield uid, tuple(values["sequence_data"].int64_list.value)


def permutation_rule(condition):
    prefix = {"S2": 2, "S3b": 1}.get(condition)
    if prefix is not None:
        return (f"keep{prefix}_shuffle_suffix",
                [(*range(prefix), *order) for order in permutations(range(prefix, 4))])
    length = {"S3a": 3, "S4": 4}[condition]
    return (f"shuffle_{length}",
            [(*order, *range(length, 4)) for order in permutations(range(length))])


def evaluate(path, axis, catalog, condition, reported):
    effective = defaultdict(list)
    counts = Counter()
    diagnostics = Counter()
    worst_per_row_error = 0.0
    if condition != "Normal":
        tag, choices = permutation_rule(condition)
    for record in lines(path):
        offset = counts["users"]
        uid, history, target_item, target_sid = axis[offset]
        assert (record["user_id"], tuple(record["history_items"]), record["target_item"],
                tuple(record["target_sid"])) == (uid, history, target_item, target_sid), (path, offset)
        counts["users"] += 1
        if condition == "Normal":
            assert record["shuffle_source_positions"] is None, (path, uid)
        else:
            expected = []
            for position in range(len(history)):
                value = hashlib.sha256(f"2026|beauty|{uid}|{position}|{tag}".encode()).digest()
                expected.append(list(choices[int.from_bytes(value, "big") % len(choices)]))
            assert record["shuffle_source_positions"] == expected, (path, uid)
            counts["shuffle_history_items"] += len(expected)
            counts["changed_history_items"] += sum(order != [0, 1, 2, 3] for order in expected)

        beams = list(map(tuple, record["candidate_sid"]))
        scores = record["scores"]
        assert len(beams) == len(scores) == len(record["scores_f32le_hex"]) == 10, (path, uid)
        assert all(math.isfinite(value) and value >= 0 for value in scores), (path, uid)
        assert [struct.pack("<f", value).hex() for value in scores] == record["scores_f32le_hex"], (path, uid)
        assert all(len(beam) == 4 for beam in beams), (path, uid)
        validity = [beam in catalog for beam in beams]
        assert record["catalog_valid"] == validity, (path, uid)
        counts["candidates"] += len(beams)
        counts["invalid_candidates"] += len(beams) - sum(validity)
        counts["duplicate_extras"] += len(beams) - len(set(beams))
        safe_counts = Counter(beams)
        counts["duplicate_rows"] += any(value > 1 for value in safe_counts.values())
        relevance = [beam == target_sid for beam in beams]
        total_relevant = sum(relevance)
        counts["target_slots"] += total_relevant
        counts["duplicate_target_rows"] += total_relevant > 1
        counts["tied_score_rows"] += len(set(scores)) < 10
        for k in (5, 10):
            order = record["topk_indices"][str(k)]
            assert len(order) == len(set(order)) == k and all(0 <= i < 10 for i in order)
            # Equal-score order is the recorded GPU top-k order. Verify the values
            # independently before using this tie-resolving evidence.
            assert [scores[i] for i in order] == sorted(scores, reverse=True)[:k], (path, uid, k)
            relevant_at_k = sum(relevance[i] for i in order)
            diagnostics[f"rows_hit@{k}"] += bool(relevant_at_k)
            recall = relevant_at_k / max(1, min(total_relevant, k))
            dcg = sum(DISCOUNT[rank] for rank, i in enumerate(order) if relevance[i])
            ideal = sum(DISCOUNT[:min(total_relevant, k)]) if total_relevant else 1
            for label, value in ((f"recall@{k}", recall), (f"ndcg@{k}", dcg / ideal)):
                diff = abs(record["metrics"][label] - value)
                worst_per_row_error = max(worst_per_row_error, diff)
                assert diff <= 1e-7, (path, uid, label, value, record["metrics"][label])
                effective[label].append(value)

    assert counts["users"] == len(axis) == reported["users"], path
    means = {key: math.fsum(values) / len(axis) for key, values in effective.items()}
    differences = {key: means[key] - reported[key] for key in means}
    assert max(map(abs, differences.values())) < 2e-8, (path, differences)
    return {"path": str(path), "sha256": digest(path), **counts, **diagnostics,
            "metrics": means, "recompute_minus_reported": differences,
            "max_per_row_metric_absolute_error": worst_per_row_error,
            "reported_loss": reported["loss"],
            "loss_verification": "No scores for teacher-forced logits or per-batch loss were stored."}


def verify_training(grid, conf, identity, historical_training, catalog, sid, torch):
    assert list(conf["betas"]) == [0.9, 0.999]
    schedule = identity["schedule"]
    expected = torch.randperm(identity["train_rows"], generator=torch.Generator().manual_seed(42))
    assert schedule == expected[:9600].tolist()
    assert len(schedule) == len(set(schedule)) == 9600
    assert len(identity["trainable"]) == 127
    assert sum(meta["elements"] for meta in identity["trainable"].values()) == 13_128_064
    status = document(grid / "status.json")
    selected = document(grid / "selected.json")
    best = selected["best"]
    last = selected["last"]
    completed = document(grid / "train/completed.json")
    raw_updates = list(lines(grid / "train/updates.jsonl"))
    optimized = defaultdict(Counter)
    loss_fields = ("actor", "kl", "gold", "total_loss", "gradient_norm_preclip", "max_abs_ratio_delta")
    for step, update in enumerate(raw_updates, 1):
        assert update["step"] == step
        assert update["training_row_indices"] == schedule[(step - 1) * 16:step * 16]
        assert update["candidates_per_group"] == 10 and update["groups"] == update["gold_weight"] == 16
        assert update["parameter_tensors_with_grad"] == 127 and update["optimizer_state_B"] == 105_025_020
        assert update["learning_rate"] == min(step / 30, 1) * 0.00005
        assert all(math.isfinite(update[name]) for name in (*loss_fields, "wall_sec", "end_unix"))
        composed = update["actor"] + update["kl"] * .04 + update["gold"] * .025
        assert math.isclose(update["total_loss"], composed, rel_tol=1e-14)
        assert update["groups"] == sum(update[key] for key in ("zero", "one", "mixed"))
        assert update["any"] == update["mixed"] + update["one"]
        for key in ("groups", "zero", "mixed", "one", "hit", "any", "invalid", "duplicates"):
            optimized["complete"][key] += update[key]
            optimized[str((step - 1) // 100 + 1)][key] += update[key]
    for step, (first, second) in enumerate(zip(raw_updates, raw_updates[1:]), 1):
        assert first["end_unix"] < second["end_unix"], step
    diagnostic_step_slot = Counter()
    recorded_group_losses = {(row["step"], row["row"]): row for row in lines(grid / "train/group_losses.jsonl")}
    diagnostics = 0
    for row in lines(grid / "train/candidates.jsonl"):
        step, slot = row["step"], row["slot"]
        diagnostic_step_slot[(step, slot)] += 1
        assert row["row"] == schedule[(step - 1) * 16 + slot]
        target = tuple(row["target"])
        source = row["source_row"]
        history = source["history_items"]
        sequence = historical_training[source["user_id"]]
        assert row["history_length"] == len(history) and sid[source["target_item"]] == target
        window = (*history, source["target_item"])
        assert any(tuple(sequence[i:i + len(window)]) == window for i in range(len(sequence)))
        beams = list(map(tuple, row["candidates"]))
        rewards = [int(beam == target and beam in catalog) for beam in beams]
        mean = sum(rewards) / len(beams)
        assert len(beams) == len(row["old_logp"]) == 10 and target in catalog
        assert row["valid"] == [beam in catalog for beam in beams]
        assert rewards == row["reward"]
        assert all(abs(observed - (reward - mean)) < 1e-7 for observed, reward in zip(row["advantages"], rewards))
        assert all(len(score) == 4 and all(math.isfinite(x) for x in score) for score in row["old_logp"])
        assert abs(sum(row["advantages"])) < 1e-6
        loss_row = recorded_group_losses[(step, row["row"])]
        assert all(math.isfinite(loss_row[k]) for k in ("actor_mean", "kl_mean", "gold_ntp", "max_abs_ratio_delta"))
        diagnostics += 1
    assert diagnostic_step_slot == Counter((step, slot) for step in range(1, 601) for slot in (0, 1))
    assert len(recorded_group_losses) == diagnostics
    assert completed["updates"] == len(raw_updates) == status["step_at_boundary"] == 600
    assert status["event"] == "route_completed" and status["exit_code"] == 0 and status["pid"] is None
    assert best == status["best"] and last == status["last"]
    archive = {tag: digest(grid / "train" / Path(receipt["checkpoint"]).name)
               for tag, receipt in (("best", best), ("last", last))}
    assert archive == {"best": best["sha256"], "last": last["sha256"]}
    events = list(lines(grid / "events.jsonl"))
    assert [(row["label"], row["code"]) for row in events if row["event"] == "stage_exited"] == [
        ("train", 0), ("evaluation", 0)]
    reference = document(grid / "train/route_audit.json")
    assert reference["reference_start_sha256"] == reference["reference_end_sha256"] == identity["assets"]["reference_state_sha256"]
    assert reference["reference_eval_mode"] and reference["reference_trainable_parameters"] == reference["reference_grad_tensors"] == 0
    assert selected["axis_sha256"] == conf["validation_axis_sha256"]
    return {"updates": len(raw_updates), "window_count": len(schedule), "candidate_count": 10 * len(schedule),
            "candidate_raw_diagnostic_groups": diagnostics, "counters_by_100_step_block": optimized,
            "first_step": {name: raw_updates[0][name] for name in (*loss_fields, "learning_rate")},
            "last_step": {name: raw_updates[-1][name] for name in (*loss_fields, "learning_rate")},
            "best": best, "last": last, "stage_wall_seconds": status["stage_wall_seconds"],
            "reference": reference, "independently_rehashed_checkpoints": archive}


def read_axis(raw_source, sid):
    return [(uid, sequence[-30:-1], sequence[-1], sid[sequence[-1]]) for uid, sequence in raw_source]


def run(grid, torch, tensorflow):
    conf = document(grid / "train/effective.json")
    identity = document(grid / "train/identity.json")
    assets = identity["assets"]
    assert assets["dataset"] == "Beauty"
    assert assets["source_commit"] == "a614d9f13871a90c7f4629bf1bf1f7cecfecdee2"
    assert assets["suffix_protocol_commit"] == "cdd8d1b63da95978cfee26d6f52cc251b91adc1c"
    assert assets["checkpoint"]["step"] == 6500 and assets["checkpoint"]["sha256"] == B0_CHECKPOINT
    assert assets["semantic_ids"]["sha256"] == SID_SHA and len(assets["verified_files"]) == 549
    assert str(conf["assets"]["checkpoint"]) == assets["checkpoint"]["path"]
    assert len({conf["seed"], conf["candidate_seed"], 42}) == 1
    assert conf["shuffle_seed"] == 2026
    pinned = {"mode": "formal", "group": 10, "batch": 16, "optimizer": "Adam", "lr": .00005,
              "warmup": 30, "weight_decay": .0001, "adam_eps": 1e-8, "grad_clip": 1.0,
              "beta": .04, "lambda_ntp": .025, "epsilon": .2, "updates": 600, "validate_every": 100,
              "evaluation_rows": None, "validation_rows": 512, "select_metric": "recall@5", "maximize": True}
    assert {key: conf[key] for key in pinned} == pinned
    source = Path(identity["cwd"])
    assert RELEASE in source.as_posix()
    frozen_conf = document(source / "grid.json")
    axis_config = source / frozen_conf["validation_axis_file"]
    assert digest(axis_config) == conf["validation_axis_sha256"]
    assert conf["validation_axis"] == document(axis_config)["rows"]
    frozen_conf.update(frozen_conf["formal"])
    assert all(conf[k] == frozen_conf[k] for k in pinned if k != "mode")
    data = Path(conf["assets"]["data"])
    catalog_path = Path(conf["assets"]["sid"])
    assert digest(catalog_path) == SID_SHA
    catalog_tensor = torch.load(catalog_path, map_location="cpu", weights_only=True)
    assert tuple(catalog_tensor.shape) == (4, 12_101)
    sid = list(map(tuple, catalog_tensor.T.tolist()))
    catalog = set(sid)
    assert len(catalog) == len(sid)
    training = dict(source_rows(data, "training", tensorflow))
    validation = read_axis(islice(source_rows(data, "evaluation", tensorflow), 512), sid)
    test = read_axis(source_rows(data, "testing", tensorflow), sid)
    assert len(set(row[0] for row in test)) == len(test) == 22_363
    # Check every source user against the original leave-two-out partition identity
    # wherever its full history fits in the stored validation/test windows.
    full_train_test_partition_comparisons = 0
    for uid, history, target, _ in test:
        previous_training = training[uid]
        test_without_two = history[:-1]
        assert tuple(previous_training[-len(test_without_two):]) == test_without_two
        if len(previous_training) == len(test_without_two):
            full_train_test_partition_comparisons += 1
    axis_from_files = [(row["user_id"], tuple(row["history_items"]), row["target_item"], tuple(row["target_sid"]))
                       for row in conf["validation_axis"]]
    assert axis_from_files == validation

    train = verify_training(grid, conf, identity, training, catalog, sid, torch)
    validations = {}
    for step in range(100, 601, 100):
        directory = grid / "train" / f"validation-{step:06d}"
        metrics = document(directory / "metrics.json")["Normal"]
        validations[str(step)] = evaluate(directory / "Normal.jsonl", validation, catalog, "Normal", metrics)
    highest = max(validations, key=lambda k: (validations[k]["metrics"]["recall@5"], -int(k)))
    assert (int(highest), validations[highest]["metrics"]["recall@5"]) == (train["best"]["step"], train["best"]["score"])
    effective = document(grid / "evaluation/effective.json")
    assert (effective["mode"], effective["split"], effective["limit"]) == ("formal", "test", None)
    assert (effective["step"], effective["checkpoint"]) == (train["best"]["step"], train["best"]["checkpoint"])
    assert tuple(effective["conditions"]) == CONDITIONS
    summary = document(grid / "evaluation/summary.json")
    tests = {condition: evaluate(grid / "evaluation" / f"{condition}.jsonl", test, catalog, condition, summary[condition])
             for condition in CONDITIONS}
    total_test_rows = sum(record["users"] for record in tests.values())
    return {"schema": 1, "status": "PASS_GRID_E_EXECUTION_SELECTION_AND_RECOMMENDATION_RECOMPUTE",
            "source": RELEASE, "upstream_checkpoint_sha256": B0_CHECKPOINT,
            "complete_sid_collision_count": len(sid) - len(catalog),
            "test_partition_checks": {"users": len(test), "complete_history_comparisons": full_train_test_partition_comparisons},
            "effective_config_sha256": digest(grid / "train/effective.json"),
            "evaluation_config_sha256": digest(grid / "evaluation/effective.json"),
            "validation_axis_sha256": conf["validation_axis_sha256"],
            "training": train, "validation": validations, "test_rows_total": total_test_rows, "test": tests}


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description=__doc__)
    argparser.add_argument("grid_directory", type=Path)
    args = argparser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import tensorflow
    import torch
    tensorflow.config.threading.set_intra_op_parallelism_threads(1)
    tensorflow.config.threading.set_inter_op_parallelism_threads(1)
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    print(json.dumps(run(args.grid_directory, torch, tensorflow), indent=2, sort_keys=True))
