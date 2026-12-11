"""Read only E artifacts on new-server; run with the system Python."""
import collections
import datetime
import hashlib
import json
import math
import sys
from pathlib import Path

job = Path("/home/bwwu/grid-audits/sid-extensions-p0/jobs/e-formal-20261208-01")
llama = job / "output/llama"
frozen = Path("/data/bwwu/experiment-e-prep/releases/7fee441bcebc86be64caefa5a2699420b30611c7/experiments/experiment_e")
steps = list(range(64, 385, 64))
conditions = ["Normal", "S2", "S3a", "S3b", "S4"]


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as handle:
        for line in handle:
            yield json.loads(line)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc(epoch):
    return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).isoformat()


def array_metrics(ordered, wanted, catalog):
    matches = [int(sid == wanted) for sid in ordered]
    first = matches.index(1) if 1 in matches else len(matches)
    values = {}
    for k in (1, 5, 10, 20):
        values[f"hit@{k}"] = float(first < k)
        if k == 1:
            continue
        values[f"ndcg@{k}"] = sum(hit / math.log(rank + 2, 2)
                                  for rank, hit in enumerate(matches[:k]))
        values[f"mrr@{k}"] = 1 / (first + 1) if first < k else 0.0
        prior = sum(catalog.get(sid, 1) for sid in ordered[:first])
        size = catalog[wanted]
        slots = max(0, min(size, k - prior)) if first < len(matches) else 0
        values[f"ItemHit@{k}"] = slots / size
        values[f"ItemNDCG@{k}"] = sum(1 / math.log2(prior + j + 2) for j in range(slots)) / size
    return matches, values


status = load(job / "status.json")
assert status["job_id"] == "e-formal-20261208-01" and status["status"] == "SUCCEEDED"
assert status["exit_code"] == 0 and not status["worker_may_be_live"]
assert status["cleanup"]["verified"] and status["cleanup"]["last_observation"]["verified_empty"]
artifact = {row["path"]: row for row in status["artifacts"]}
route_status = load(llama / "status.json")
assert route_status["event"] == "route_completed" and route_status["exit_code"] == 0
assert route_status["step_at_boundary"] == route_status["target_steps"] == 384

events = list(rows(llama / "events.jsonl"))
labels = [label for step in steps for label in (f"train-{step:06}", f"validation-{step:06}")]
labels.append("evaluation")
started = [event for event in events if event["event"] == "stage_started"]
exited = [event for event in events if event["event"] == "stage_exited"]
assert [event["label"] for event in started] == labels
assert [(event["label"], event["code"]) for event in exited] == [(label, 0) for label in labels]
assert collections.Counter(event["event"] for event in events) == {
    "waiting_for_device": 13, "stage_started": 13, "stage_exited": 13,
    "selection_committed": 6, "route_completed": 1}
phases = [{
    "stage": begin["label"], "start_utc": utc(begin["unix"]), "end_utc": utc(end["unix"]),
    "exit_code": end["code"], "elapsed_seconds": end["unix"] - begin["unix"],
} for begin, end in zip(started, exited, strict=True)]

eval_dir = llama / "evaluation"
evaluation = load(eval_dir / "effective_eval.json")
data = evaluation["data_identity"]["data"]
for identity in data.values():
    assert digest(Path(identity["path"])) == identity["sha256"]
index = load(Path(data["index"]["path"]))
inter = load(Path(data["inter"]["path"]))
items = load(Path(data["item"]["path"]))
assert len(index) == 9922 and len(inter) == 24772 and set(index) == set(items)
catalog = collections.Counter("".join(codes) for codes in index.values())
assert len(catalog) == 9897 and sum(n > 1 for n in catalog.values()) == 23
added_tokens = Path(evaluation["data_identity"]["b0_adapter"]) / "added_tokens.json"
assert digest(added_tokens) == evaluation["data_identity"]["b0_adapter_files"]["added_tokens.json"]["sha256"]
token_ids = load(added_tokens)
token_catalog = collections.Counter(tuple(token_ids[token] for token in codes) for codes in index.values())
axis_file = frozen / "validation-llama.json"
axis_identity = digest(axis_file)
assert axis_identity == load(llama / "selected.json")["axis_sha256"]
axis = load(axis_file)["rows"]
assert len(axis) == 512 and len({row["user_id"] for row in axis}) == 512
assert [row["row_idx"] for row in axis] == [i * len(inter) // len(axis) for i in range(len(axis))]
user_id_by_position = list(inter)

validation = []
for step in steps:
    step_dir = llama / f"validation-{step:06}"
    selection = load(llama / f"selection-{step:06}.json")
    effective = load(step_dir / "effective.json")
    assert effective["split"] == "validation" and effective["step"] == step
    assert effective["validation_axis_sha256"] == axis_identity
    assert effective["checkpoint"] == selection["last"]["checkpoint"]
    aggregates = collections.defaultdict(list)
    anomalies = collections.Counter()
    predictions = step_dir / "Normal/predictions.jsonl"
    assert digest(predictions) == artifact[str(predictions.relative_to(job))]["sha256"]
    observed = 0
    for expected, row in zip(axis, rows(predictions), strict=True):
        observed += 1
        for key in ("row_idx", "user_id", "target_item_id", "target", "history_item_ids", "input_token_ids"):
            assert row[key] == expected[key], (step, key, row["row_idx"])
        uid, item, wanted = row["user_id"], row["target_item_id"], row["target"]
        assert uid == user_id_by_position[row["row_idx"]]
        assert item == str(inter[uid][-2]) and wanted == "".join(index[item])
        cands = row["candidates"]
        assert [c["generation_order"] for c in cands] == list(range(20))
        scores = [c["sequence_score"] for c in cands]
        assert all(math.isfinite(s) for s in scores)
        ordered_ids = sorted(range(20), key=lambda i: (-scores[i], i))
        assert ordered_ids == row["sorted_generation_order"]
        sids = [cands[i]["raw_decoded"].rsplit("Response:", 1)[-1].strip().replace(" ", "") for i in ordered_ids]
        assert sids == [cands[i]["sid"] for i in ordered_ids]
        relevance, values = array_metrics(sids, wanted, catalog)
        assert relevance == row["relevance"] and values == row["metrics"]
        for key, value in values.items():
            aggregates[key].append(value)
        anomalies["invalid_complete_sid_candidates"] += sum(sid not in catalog for sid in sids)
        anomalies["duplicate_candidate_occurrences"] += len(sids) - len(set(sids))
        anomalies["colliding_sid_candidate_occurrences"] += sum(catalog[sid] > 1 for sid in sids)
        anomalies["targets_with_colliding_sid"] += catalog[wanted] > 1
    formal = load(step_dir / "Normal/metrics.json")
    assert observed == formal["users"] == 512 and formal["candidates"] == 10240
    assert dict(anomalies) == formal["anomalies"]
    assert all(math.fsum(values) / observed == formal[key] for key, values in aggregates.items())
    count = int(sum(aggregates["hit@5"]))
    assert count / observed == formal["hit@5"] == selection["score"]
    validation.append({"step": step, "users": observed, "hit5_count": count,
                       "hit5": formal["hit@5"], "best_after": selection["best"]["step"]})
best = max(validation, key=lambda x: (x["hit5"], -x["step"]))
selected = load(llama / "selected.json")
assert selected["metric"] == "hit@5" and selected["best"]["step"] == best["step"] == 64
assert selected["best"]["score"] == best["hit5"] and selected["last"]["step"] == 384
assert selected["best"] == route_status["best"] and selected["last"] == route_status["last"]
for role in ("best", "last"):
    info = selected[role]
    checkpoint = Path(info["checkpoint"])
    identity = artifact[str(checkpoint.relative_to(job))]
    assert checkpoint.is_file() and checkpoint.stat().st_size == identity["bytes"]
    assert info["sha256"] == identity["sha256"]
    info["observed_bytes"] = checkpoint.stat().st_size

eval_effective = load(eval_dir / "effective.json")
assert eval_effective["checkpoint"] == selected["best"]["checkpoint"]
assert eval_effective["step"] == selected["best"]["step"] and eval_effective["split"] == "test"
assert eval_effective["limit"] is None and eval_effective["conditions"] == conditions
summary = load(eval_dir / "summary.json")
assert list(summary) == conditions
for condition in conditions:
    condition_metrics = load(eval_dir / condition / "metrics.json")
    assert summary[condition] == condition_metrics
    assert condition_metrics["users"] == len(inter) and condition_metrics["candidates"] == len(inter) * 20

test_recheck = {}
if "--test" in sys.argv:
    for condition in conditions:
        condition_metrics = summary[condition]
        predictions = eval_dir / condition / "predictions.jsonl"
        sums = collections.defaultdict(list)
        anomaly = collections.Counter()
        hasher = hashlib.sha256()
        with predictions.open("rb") as stream:
            for location, (uid, line) in enumerate(zip(user_id_by_position, stream, strict=True)):
                hasher.update(line)
                row = json.loads(line)
                item = str(inter[uid][-1])
                wanted = "".join(index[item])
                assert (row["row_idx"], row["user_id"], row["target_item_id"], row["target"]) == (
                    location, uid, item, wanted), (condition, location)
                assert row["history_item_ids"] == list(map(str, inter[uid][-21:-1]))
                assert row["target_group_size"] == catalog[wanted]
                beams = row["candidates"]
                assert [beam["generation_order"] for beam in beams] == list(range(20))
                score = [beam["sequence_score"] for beam in beams]
                assert all(math.isfinite(s) for s in score)
                ranks = sorted(range(20), key=lambda i: (-score[i], i))
                assert ranks == row["sorted_generation_order"]
                sids = [beams[i]["raw_decoded"].rsplit("Response:", 1)[-1].strip().replace(" ", "") for i in ranks]
                assert sids == [beams[i]["sid"] for i in ranks]
                relevance, values = array_metrics(sids, wanted, catalog)
                assert relevance == row["relevance"] and values == row["metrics"]
                for key, value in values.items():
                    sums[key].append(value)
                anomaly["invalid_complete_sid_candidates"] += sum(sid not in catalog for sid in sids)
                anomaly["duplicate_candidate_occurrences"] += len(sids) - len(set(sids))
                anomaly["colliding_sid_candidate_occurrences"] += sum(catalog[sid] > 1 for sid in sids)
                anomaly["targets_with_colliding_sid"] += catalog[wanted] > 1
        assert hasher.hexdigest() == artifact[str(predictions.relative_to(job))]["sha256"]
        assert dict(anomaly) == condition_metrics["anomalies"]
        assert all(math.fsum(cases) / len(inter) == condition_metrics[key] for key, cases in sums.items())
        test_recheck[condition] = {
            "prediction_sha256": hasher.hexdigest(), "unique_users": len(inter),
            "ranked_candidates": len(inter) * 20,
            "hit_counts": {key: int(sum(cases)) for key, cases in sums.items() if key.startswith("hit@")},
            "anomalies": dict(anomaly),
        }

train_aggregate = collections.Counter()
diagnostic_aggregate = collections.Counter()
train_wall_seconds = []
schedule = None
previous = None
train_config = None
resume = []
for end in steps:
    train_dir = llama / f"train-{end:06}"
    config = load(train_dir / "effective.json")
    if train_config is None:
        train_config = config
    assert config == train_config
    completed = load(train_dir / "completed.json")
    identity = load(train_dir / "training_started.json")
    updates = list(rows(train_dir / "updates.jsonl"))
    group_losses = list(rows(train_dir / "group_losses.jsonl"))
    diagnostics = list(rows(train_dir / "candidates.jsonl"))
    assert identity["job_id"] == status["job_id"] and identity["completed"] == end - 64 and identity["end"] == end
    if schedule is None:
        schedule = identity["schedule_sha256"]
    assert identity["schedule_sha256"] == schedule
    assert completed["updates"] == end
    assert [r["step"] for r in updates] == list(range(end - 63, end + 1))
    assert len(updates) * 2 == len(group_losses) == len(diagnostics)
    expected_rows = [(row["step"], item) for row in updates for item in row["training_row_indices"][:2]]
    assert [(row["step"], row["row"]) for row in group_losses] == expected_rows
    assert [(row["step"], row["row"], row["slot"]) for row in diagnostics] == [
        (row["step"], item, slot) for row in updates for slot, item in enumerate(row["training_row_indices"][:2])]
    for row in diagnostics:
        target = tuple(row["target"])
        candidates = [tuple(candidate) for candidate in row["candidates"]]
        assert len(candidates) == 20 and target in token_catalog
        assert row["valid"] == [candidate in token_catalog for candidate in candidates]
        assert row["reward"] == [float(candidate == target) for candidate in candidates]
        mean = sum(row["reward"]) / len(candidates)
        assert all(abs(adv - (hit - mean)) <= 6e-8 for adv, hit in zip(row["advantages"], row["reward"], strict=True))
        diagnostic_aggregate.update({
            "groups": 1, "candidates": len(candidates),
            "colliding_target_groups": token_catalog[target] > 1,
            "colliding_candidate_occurrences": sum(token_catalog[candidate] > 1 for candidate in candidates),
            "invalid_candidate_occurrences": len(candidates) - sum(row["valid"]),
            "duplicate_candidate_occurrences": len(candidates) - len(set(candidates)),
        })
    if previous:
        proof = load(train_dir / "resumed.json")
        assert proof["source"] == previous["last"]["checkpoint"]
        assert proof["completed"] == end - 64 and proof["best"] == previous["best"]
        assert proof["consumed"] == {"job_id": status["job_id"], "route": "llama",
                                      "schedule_sha256": schedule, "windows_consumed": (end - 64) * 4}
        assert proof["next_row_indices"] == updates[0]["training_row_indices"]
        assert proof["optimizer_lr"] == config["lr"]
        resume.append({"step": proof["completed"], "windows_consumed": proof["consumed"]["windows_consumed"],
                       "exact_tensor_rng_readback": proof["tensor_and_all_rng_exact_readback"]})
    previous = load(llama / f"selection-{end:06}.json")
    for row in updates:
        assert row["groups"] == 4 and row["candidates_per_group"] == 20
        assert row["mixed"] + row["zero"] + row["one"] == 4 and row["any"] == row["mixed"] + row["one"]
        assert row["parameter_tensors_with_grad"] == 450
        expected_loss = row["actor"] + config["lambda_ntp"] * row["gold"] + config["beta"] * row["kl"]
        assert row["total_loss"] == expected_loss and math.isfinite(expected_loss)
        assert row["learning_rate"] == config["lr"] * min(1.0, row["step"] / config["warmup"])
        train_wall_seconds.append(row["wall_sec"])
        train_aggregate.update({key: row[key] for key in ("hit", "any", "mixed", "zero", "one", "invalid", "duplicates", "groups")})
assert train_aggregate["groups"] == 1536 and len(train_wall_seconds) == 384
print(json.dumps({
    "job": {k: status[k] for k in ("job_id", "status", "exit_code", "started_at", "ended_at", "worker_may_be_live")},
    "validation": validation, "selected": selected, "stages": phases,
    "stage_wall_seconds": route_status["stage_wall_seconds"], "queue_seconds": route_status["queue_seconds"],
    "resume": resume, "train_aggregate": dict(train_aggregate), "updates": len(train_wall_seconds),
    "train_diagnostics": dict(diagnostic_aggregate),
    "full_original_test_recheck": test_recheck,
    "train_optimizer_wall_seconds": math.fsum(train_wall_seconds),
    "eval_main": {condition: {key: summary[condition][key] for key in ("users", "hit@5", "hit@10", "ndcg@5", "ndcg@10")}
                  for condition in conditions},
}, ensure_ascii=False, indent=2))
