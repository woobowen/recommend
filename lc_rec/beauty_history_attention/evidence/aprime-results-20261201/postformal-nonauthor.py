"""Read-only independent closeout of the two frozen LETTER Beauty runs."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np


MODES = ("normal", "shuffle2", "shuffle3a", "shuffle3b", "shuffle4")
CUTOFFS = (5, 10, 20)
METRICS = ["hit@1", "hit@5", "hit@10", "hit@20"] + [
    f"{name}@{k}" for name in ("ndcg", "mrr", "ItemHit", "ItemNDCG") for k in CUTOFFS
]
USERS, BEAMS, RESAMPLES = 22363, 20, 5000
EPOCH_STEPS = (2053, 4107, 6160, 8214)
B_COMMIT = "f35a06132c9a969b04b782f8d98f32de966da947"
B_GENERATION_COMPLETION = "257a71e8d60fef93f4e2d7ffdafba2745a3d448969468cc2653170adfce206bf"
B_METRICS_COMPLETION = "59f9c5a62165848d5c2b762f23bba432d6a117d0d641a90490755f118f826cec"
DISCOUNT = tuple(1 / math.log2(rank + 1) for rank in range(1, BEAMS + 1))
TOLERANCE = 1e-13


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode()


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else stream_hash(source)


def stream_hash(source):
    h = hashlib.sha256()
    for block in iter(lambda: source.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def timestamp(stamp):
    return datetime.fromisoformat(stamp)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def matched(a, b, limit=TOLERANCE):
    assert np.shape(a) == np.shape(b)
    diff = float(np.max(np.abs(np.asarray(a) - b)))
    assert diff <= limit, diff
    return diff


def source_check(plan, baseline):
    manifests = []
    for setup in (plan, baseline):
        root = Path(setup["snapshot"])
        manifest = root / "SOURCE.sha256"
        assert sha(manifest) == setup["snapshot_manifest_sha256"]
        entries = {}
        for line in manifest.read_text().splitlines():
            expected, name = line.split("  ", 1)
            path = root / name
            assert path.resolve() == path and path.is_file() and name not in entries and sha(path) == expected
            entries[name] = expected
        manifests.append(entries)
        assert sha(Path(setup["train_config"])) == setup["config_sha256"]
        assert sha(Path(setup["evaluation_config"])) == setup["evaluation_config_sha256"]
    a, b = manifests
    variants = [load(Path(setup["train_config"])) for setup in (plan, baseline)]
    assert variants[0] == variants[1] | {"mode": "causal"}
    aeval, beval = [load(Path(setup["evaluation_config"])) for setup in (plan, baseline)]
    assert aeval == beval | {"user_axis": "insertion order of frozen Beauty.inter.json"}
    changes = sorted(k for k, v in b.items() if a.get(k) != v)
    assert set(changes) <= {"lc_rec/beauty_history_attention/" + name for name in (
        "evaluate.py", "formal.py", "train.py", "README.md", "test_formal.py", "test_prediction_store.py"
    )}
    return {"source_files": {"A′": len(a), "B": len(b)}, "files_changed_from_B": changes,
            "files_shared_from_B": len(b) - len(changes)}


def check_terminal(root, plan_path, plan, job_dir):
    marker = load(root / "complete.json")
    job_id = job_dir.name
    assert marker["status"] == "COMPLETE" and marker["job_id"] == job_id
    assert marker["plan_sha256"] == sha(plan_path) and marker["run_commit"] == plan["run_commit"]
    runner = Path(plan["runner"])
    assert sha(runner) == plan["runner_sha256"] and sha(runner.with_suffix(".py.deployment.json")) == plan["runner_deployment_sha256"]
    status = json.loads(subprocess.check_output(
        ["/usr/bin/python3", "-I", "-S", "-B", str(runner), "query", str(job_dir)]
    ))
    assert status["status"] == "SUCCEEDED" and status["exit_code"] == 0
    assert status["cleanup_verified"] is True and status["cleanup"] == load(job_dir / "cleanup.json")
    assert all(not status[key] for key in ("supervisor_alive", "worker_alive", "workgroup_live"))
    request, accepted = [load(job_dir / name) for name in ("request.json", "accepted.json")]
    assert canonical(request) and digest(canonical(request)) == accepted["request_sha256"] == status["request_sha256"]
    assert request["capture_version"] == plan["run_commit"] and request["cwd"] == plan["snapshot"]
    assert request["env"]["CUDA_VISIBLE_DEVICES"] == plan["gpu_uuid"] and request["timeout_seconds"] == 230400
    assert load(root / "attempt-r1/stage.json")["phase"] == "complete"
    receipts = {}
    for label in ("training", "generation", "metrics", "comparison"):
        path = root / "attempt-r1" / f"{label}-execution.json"
        execution = load(path)
        receipts[label] = {"sha256": sha(path), "timeout_seconds": execution["timeout_seconds"],
                           "argv_head": execution["argv"][:5]}
    initial, final = [load(root / "attempt-r1" / f"resources-{kind}.json") for kind in ("start", "end")]
    assert initial["disk_free_bytes"] >= plan["budgets"]["minimum_start_free_bytes"]
    assert all(record["gpu"][1] == plan["gpu_uuid"] and not record["compute"] for record in (initial, final))
    elapsed = (timestamp(status["ended_at"]) - timestamp(status["started_at"])).total_seconds()
    assert 0 < elapsed <= plan["budgets"]["chain_seconds"]
    pairs = (("training_sha256", root / "training-result.json"),
             ("training_alignment_sha256", root / "training-alignment.json"),
             ("metrics_summary_sha256", Path(marker["metrics"]) / "summary.json"),
             ("comparison_completion_sha256", Path(marker["comparison"]) / "completion.json"))
    assert all(sha(path) == marker[key] for key, path in pairs)
    final_stage = {"status": status["status"], "exit_code": status["exit_code"], "cleanup_verified": True,
                   "started_at": status["started_at"], "ended_at": status["ended_at"], "elapsed_seconds": elapsed,
                   "job_id": job_id, "request_sha256": status["request_sha256"], "stage_execution": receipts,
                   "gpu_uuid": plan["gpu_uuid"], "initial_free_bytes": initial["disk_free_bytes"],
                   "terminal_free_bytes": final["disk_free_bytes"]}
    return marker, final_stage


def train_check(root, b_root, plan, job):
    a_dir, b_dir = (p / "training-r1" for p in (root, b_root))
    ar, br = (load(p / "rank0.json") for p in (a_dir, b_dir))
    shared = ("historical_commit", "versions", "data_identity", "base_model_identity", "tokenizer_identity",
              "parameter_inventory", "effective_ds", "optimizer_parameter_names", "optimizer_parameter_count",
              "execution_profile", "sample_flow", "initialization", "rng_scope", "trainer_loop_patch_sha256")
    assert all(ar[key] == br[key] for key in shared)
    args = {"output_dir", "logging_dir", "run_name"}
    assert {k: v for k, v in ar["training_arguments"].items() if k not in args} == {
        k: v for k, v in br["training_arguments"].items() if k not in args
    }
    assert ar["global_step"] == br["global_step"] == EPOCH_STEPS[-1] and ar["epoch"] == br["epoch"] == 4
    assert ar["mode"] == "causal" and br["mode"] == "bidirectional"
    assert ar["run_commit"] == plan["run_commit"] and br["run_commit"] == B_COMMIT
    assert ar["initial_global_step"] == 0 and ar["initialization"]["starts_from_old_adapter"] is False
    assert ar["initialization"]["checkpoint_resume"] is None
    assert ar["attention"]["qkv_dtypes"] == br["attention"]["qkv_dtypes"]
    assert ar["attention"]["qkv_dtypes"] == {"torch.bfloat16/torch.bfloat16/torch.bfloat16": 4921216}
    assert ar["attention"]["cuda_backend"] == br["attention"]["cuda_backend"] == "EFFICIENT_ATTENTION only"
    order = []
    epochs = []
    for i in range(1, 5):
        raw = (a_dir / f"epoch{i}_rows.json").read_bytes()
        assert raw == (b_dir / f"epoch{i}_rows.json").read_bytes()
        record = json.loads(raw)
        rows, = record["ranks"]
        left, right = record["audit"]["historical_logical_rank_rows"]
        assert len(rows) == 131424 and len(set(rows)) == 131413 and len(left) == len(right) == 65712
        assert all(rows[2*j:2*j+16] == left[j:j+8] + right[j:j+8] for j in range(0, len(left), 8))
        order.extend(rows)
        epochs.append({"epoch": i, "sha256": digest(raw), "rows": len(rows), "distinct": len(set(rows))})
    batches = [order[i:i+64] for i in range(0, len(order), 64)]
    assert len(batches) == 8214 and all(len(batch) == 64 for batch in batches)
    all_events = []
    signatures = []
    fields = ("input_sha256", "label_sha256", "history_sid_mask_sha256", "shape", "history_tokens_per_row")
    for directory in (a_dir, b_dir):
        with (directory / "events.rank0.jsonl").open() as source:
            events = list(map(json.loads, source))
        rows = [row for row in events if row["event"] == "batch"]
        index = {(row["epoch_index"], row["loader_yielded"]): tuple(row[field] for field in fields) for row in rows}
        assert len(index) == len(rows) == 312
        signatures.append(index)
        all_events.append(events)
    assert signatures[0] == signatures[1]
    e = all_events[0]
    assert all(row["attempt_job_id"] == job for row in e)
    train = load(root / "training-result.json")
    actual_valid = [(row["step"], row["values"]["eval_loss"]) for row in e
                    if row["event"] == "log" and "eval_loss" in row["values"]]
    assert tuple(step for step, _ in actual_valid) == EPOCH_STEPS
    assert all(math.isfinite(loss) for _, loss in actual_valid)
    assert [list(record) for record in actual_valid] == train["validation_losses"]
    for step, loss in actual_valid:
        receipt = load(a_dir / "checkpoint_receipts" / f"step-{step}-{job}.json")
        assert receipt["attempt_job_id"] == job and receipt["global_step"] == step and receipt["eval_loss"] == loss
        assert receipt["run_commit"] == plan["run_commit"] and receipt["config_sha256"] == plan["config_sha256"]
        assert float(receipt["epoch"]) == EPOCH_STEPS.index(step)+1
    step, loss = min(actual_valid, key=lambda pair: (pair[1], pair[0]))
    selection = load(a_dir / "best_selection.json")
    assert loss == ar["best_metric"] == selection["value"] == train["best_eval_loss"]
    assert ar["best_checkpoint"] == selection["checkpoint"] == train["best_checkpoint"]
    assert selection["loaded_best_checkpoint_step"] == step and selection["export_matches_selected_checkpoint_tensors"]
    assert selection["adapter_sha256"] == train["adapter_sha256"]
    adapter = Path(train["adapter"])
    candidate = Path(train["best_checkpoint"])
    assert sha(candidate / "complete.json") == train["checkpoint_manifest_sha256"]
    assert sha(adapter / "history_attention.json") == train["adapter_manifest_sha256"]
    assert sha(adapter / "adapter_model.bin") == train["adapter_sha256"]
    steps = [row for row in e if row["event"] == "optimizer_step"]
    assert all(math.isfinite(row["grad_norm"]) and all(map(math.isfinite, row["lr"])) for row in steps)
    assert [row["step"] for row in steps] == list(range(10, 8211, 10))
    digest_groups = digest(canonical(batches))
    assert digest_groups == "83afc71934bffdc346c7e9dba1d30410bb573c0aa53728299e9d62f20b2370ab"
    return train, {"alignment_fields": shared, "epochs": epochs, "global_group_sha256": digest_groups,
                   "pairwise_observed_batch_tensors": 312, "validation_rows": ar["data"]["valid_rows"],
                   "optimizer_tensors": len(ar["optimizer_parameter_names"]), "optimizer_updates": ar["global_step"],
                   "checkpoint": step, "validations": actual_valid, "peak_reserved_bytes": ar["peak_reserved_bytes"],
                   "elapsed_seconds": ar["elapsed_seconds"], "formal_Aprime_rank0_sha256": sha(a_dir / "rank0.json"),
                   "formal_B_rank0_sha256": sha(b_dir / "rank0.json")}


def row_metrics(row, target, token_symbols, counts):
    beams = row["candidates"]
    assert len(beams) == BEAMS
    ordered = sorted(range(BEAMS), key=lambda j: (-beams[j]["sequence_score"], j))
    assert ordered == row["sorted_generation_order"]
    for j, beam in enumerate(beams):
        seq = beam["generated_token_ids"]
        assert beam["generation_order"] == j and math.isfinite(beam["sequence_score"])
        assert beam["eos_position"] == 4 and seq[4] == 2 and set(seq[5:]) <= {0, 2}
        assert "".join(token_symbols[token] for token in seq[:4]) == beam["sid"]
        assert beam["raw_decoded"].rpartition("Response:")[2].strip().replace(" ", "") == beam["sid"]
    ordered_sids = [beams[j]["sid"] for j in ordered]
    hit_ranks = [j for j, sid in enumerate(ordered_sids, 1) if sid == target]
    assert row["relevance"] == [int(sid == target) for sid in ordered_sids]
    first = next(iter(hit_ranks), BEAMS + 1)
    before_first = sum(counts.get(sid, 1) for sid in ordered_sids[:first-1])
    item_positions = range(before_first + 1, before_first + 1 + counts[target]) if hit_ranks else ()
    values = [int(first <= k) for k in (1, *CUTOFFS)]
    values += [sum(DISCOUNT[j-1] for j in hit_ranks if j <= k) for k in CUTOFFS]
    values += [1/first if first <= k else 0 for k in CUTOFFS]
    values += [sum(j <= k for j in item_positions) / counts[target] for k in CUTOFFS]
    values += [sum(DISCOUNT[j-1] for j in item_positions if j <= k) / counts[target] for k in CUTOFFS]
    return values, first if hit_ranks else 0


def generation_check(root, b_root, plan, train, replay):
    bases = [p / "generation" for p in (root, b_root)]
    config = [load(p / "generation-spec.json") for p in bases]
    end = [load(p / "final/completion.json") for p in bases]
    for base, completion in zip(bases, end, strict=True):
        assert sha(base / "generation-spec.json") == completion["spec_sha256"]
        assert sha(base / "generation-runtime.json") == completion["runtime_sha256"]
    assert sha(bases[1] / "final/completion.json") == B_GENERATION_COMPLETION
    reports = [load(p / "final/generation.json") for p in bases]
    assert config[0]["binding"]["adapter_sha256"] == train["adapter_sha256"]
    assert reports[0]["checkpoint_manifest_sha256"] == train["adapter_manifest_sha256"]
    assert reports[0]["history_attention"] == load(Path(train["adapter"]) / "history_attention.json")
    assert reports[0]["RUN_COMMIT"] == plan["run_commit"] and reports[1]["RUN_COMMIT"] == B_COMMIT
    for key in ("generation", "backend", "versions", "tokenizer", "allowed_callback_sha256", "data_identity",
                "model", "frozen_entry_sha256", "author_sources"):
        assert reports[0][key] == reports[1][key]
    assert reports[0]["backend"] == "eager" and reports[0]["generation"]["num_beams"] == 20
    assert reports[0]["generation"]["num_return_sequences"] == 20
    assert reports[0]["generation"]["do_sample"] is False
    assert reports[0]["strict_adapter_reload"]["keys"] == 450
    assert all(row["finite_and_exact_after_explicit_dtype_conversion"] for row in
               reports[0]["strict_adapter_reload"]["tensor_checks"].values())
    assert reports[0]["attention_runtime"]["bidirectional_mask_calls"] == 0
    assert reports[1]["attention_runtime"]["bidirectional_mask_calls"] == USERS * len(MODES)
    for record in reports:
        a = record["attention_runtime"]
        assert (a["prefill_calls"], a["cached_calls"], a["cache_reorders"]) == (111815, 447260, 559075)
        assert a["native_mask_dtypes"] == {"torch.bfloat16": 559075}
        assert record["generated_this_attempt"] == USERS and record["reused_users"] == 0
    assignment = config[0]["assignment"]
    assert assignment == config[1]["assignment"] and sorted(assignment) == list(range(USERS))
    token_symbols = {token: symbol for symbol, token in load(replay / "audit.json")["token_ids"].items()}
    records = list(map(json.loads, (replay / "inputs.jsonl").read_bytes().splitlines()))
    data = Path(plan["data_root"]) / "Beauty"
    catalog = {item: "".join(sid) for item, sid in load(data / "Beauty.index.json").items()}
    user_data = load(data / "Beauty.inter.json")
    users = list(user_data)
    targets = [str(items[-1]) for items in user_data.values()]
    counts = Counter(catalog.values())
    assert (len(users), len(catalog), len(counts)) == (USERS, 12101, 12088)
    user_axis = digest(canonical(users))
    assert all(c["binding"]["user_axis_sha256"] == user_axis for c in config)
    chunks = []
    for base, spec, completion in zip(bases, config, end, strict=True):
        refs = [load(p) for p in sorted((base / "chunks").glob("*/chunk.json"))]
        assert len(refs) == math.ceil(USERS / spec["chunk_users"]) == 699
        assert [member["ordinal"] for member in refs] == list(range(len(refs)))
        assert all(member["spec_sha256"] == completion["spec_sha256"] for member in refs)
        assert [i for item in refs for i in item["assignment"]] == assignment
        chunks.append(refs)
    values = np.empty((2, len(MODES), USERS, len(METRICS)))
    ranks = np.empty((2, len(MODES), USERS), dtype=np.int64)
    needed = {record["row_idx"] for record in records if any(not r["input_changed"] for r in record["conditions"].values())}
    normal = [{}, {}]
    diagnostics = {}
    for k, mode in enumerate(MODES):
        by_run = []
        for j, (base, complete, chunk_refs) in enumerate(zip(bases, end, chunks, strict=True)):
            name = f"{mode}/predictions.rank0.jsonl"
            whole = hashlib.sha256()
            trace = hashlib.sha256()
            weights = hashlib.sha256()
            size = 0
            identical = 0
            with (base / "final" / name).open("rb") as source:
                for chunk in chunk_refs:
                    segment = hashlib.sha256()
                    length = 0
                    for i in chunk["assignment"]:
                        raw = source.readline()
                        whole.update(raw)
                        segment.update(raw)
                        size += len(raw)
                        length += len(raw)
                        row, record = json.loads(raw), records[i]
                        expected = (record["conditions"][mode] if k else
                                    {"input_sha256": record["original_sha256"], "permutation_ids": [], "input_changed": False})
                        sid = catalog[targets[i]]
                        assert (row["row_idx"], row["user_id"], row["target_item_id"], row["target"]) == (i, users[i], targets[i], sid)
                        assert record["user_id"] == users[i] and record["target"] == sid and row["prompt_id"] == 0
                        shuffle = row["shuffle"]
                        prefill = shuffle["actual_prefill"]
                        ids = row["input_token_ids"]
                        assert len(ids) == row["input_nonpadding_tokens"] == record["encoded_length"]
                        assert digest(canonical(ids)) == prefill["input_sha256"] == expected["input_sha256"]
                        assert prefill["attention_mask_sha256"] == record["attention_mask_sha256"] == digest(canonical([1]*len(ids)))
                        assert prefill["position_ids_sha256"] == digest(canonical(list(range(len(ids)))))
                        mask = [tok in token_symbols for tok in ids]
                        assert prefill["history_sid_mask_sha256"] == digest(canonical(mask))
                        assert sum(mask) == record["visible_history_length"] * 4
                        assert (prefill["cache_length"], prefill["beam_expansion"]) == (0, 20)
                        assert shuffle["permutation_ids"] == expected["permutation_ids"] and shuffle["input_changed"] == expected["input_changed"]
                        if mode == "shuffle3b":
                            assert shuffle["permutation_ids"] == record["conditions"]["shuffle3a"]["permutation_ids"]
                        trace.update(canonical([i, users[i], targets[i], sid, ids, shuffle["permutation_ids"], prefill]) + b"\n")
                        values[j, k, i], ranks[j, k, i] = row_metrics(row, sid, token_symbols, counts)
                        if i in needed and (k == 0 or not expected["input_changed"]):
                            signature = digest(canonical(row["candidates"]))
                            if k == 0:
                                normal[j][i] = signature
                            else:
                                assert signature == normal[j][i]
                                identical += 1
                    expected_file = chunk["files"][mode]
                    assert {"bytes": length, "sha256": segment.hexdigest()} == expected_file
                    actual_file = base / "chunks" / f"{chunk['ordinal']:06d}" / f"{mode}.jsonl"
                    assert actual_file.stat().st_size == length and sha(actual_file) == segment.hexdigest()
                    weights.update(bytes.fromhex(segment.hexdigest()))
                assert source.read(1) == b""
            assert {"bytes": size, "sha256": whole.hexdigest()} == complete["files"][name]
            assert identical == reports[j]["conditions"][mode]["identical_to_normal_rows"]
            by_run.append({"input_sha256": trace.hexdigest(), "candidate_sha256": whole.hexdigest(),
                           "all_chunk_candidate_content_sha256": weights.hexdigest(), "bytes": size,
                           "identity_rows": identical, "users": USERS, "candidates": USERS*BEAMS})
        assert by_run[0]["input_sha256"] == by_run[1]["input_sha256"]
        diagnostics[mode] = {"A′": by_run[0], "B": by_run[1]}
        print("verified raw " + mode, file=__import__("sys").stderr, flush=True)
    return values, ranks, diagnostics, user_axis, reports, users, targets


def statistics_check(root, b_root, marker, plan, values, ranks, user_axis, users, targets):
    dest = Path(marker["comparison"])
    for member, identity in load(dest / "completion.json")["files"].items():
        p = dest / member
        assert p.stat().st_size == identity["bytes"] and sha(p) == identity["sha256"]
    assert sha(b_root / "attempt-r1/metrics/completion.json") == B_METRICS_COMPLETION
    exact_user = {}
    for j, base in enumerate((Path(marker["metrics"]), b_root / "attempt-r1/metrics")):
        overall = load(base / "summary.json")
        run_commit = plan["run_commit"] if j == 0 else B_COMMIT
        assert overall["run_commit"] == overall["evaluation_commit"] == run_commit
        assert overall["status"] == "PASS_V2_EVALUATION" and overall["users_per_condition"] == USERS
        exact_user[str(j)] = {}
        for i, condition in enumerate(MODES):
            p = base / condition
            official = load(p / "summary.json")
            with np.load(p / "primary/per_user_metrics.npz", allow_pickle=False) as raw_scores:
                metric_order = list(raw_scores["keys"])
                assert np.array_equal(raw_scores["row_idx"], np.arange(USERS))
                assert str(raw_scores["user_axis_sha256"]) == user_axis
                official_values = raw_scores["values"][:, [metric_order.index(m) for m in METRICS]]
            exact_user[str(j)][condition] = matched(values[j, i], official_values)
            point = values[j, i].mean(axis=0)
            matched(point, [official["metrics"][m] for m in METRICS])
    with np.load(dest / "arrays.npz", allow_pickle=False) as archive:
        assert archive["model"].tolist() == ["A′", "B"] and archive["condition"].tolist() == list(MODES)
        assert archive["metric"].tolist() == METRICS
        assert archive["user_id"].tolist() == users and archive["target_item_id"].tolist() == targets
        assert np.array_equal(archive["row_idx"], np.arange(USERS)) and str(archive["user_axis_sha256"]) == user_axis
        assert np.array_equal(archive["first_target_rank"], ranks)
        comparison_delta = matched(archive["per_user_values"], values)
        expected_draws = archive["bootstrap_means"]
    # Deliberately use indexed user gathers rather than the formal occurrence-count matrix product.
    input_matrix = np.ascontiguousarray(values.transpose(2, 0, 1, 3)).reshape(USERS, -1)
    rng = np.random.Generator(np.random.PCG64(20261113))
    hasher = hashlib.sha256()
    simulated = np.empty((RESAMPLES, 2, len(MODES), len(METRICS)))
    max_diff = 0.0
    for i in range(RESAMPLES):
        sampled = rng.integers(USERS, size=USERS, dtype=np.int64)
        hasher.update(sampled.astype("<i8", copy=False).tobytes())
        drawn = input_matrix[sampled].mean(axis=0).reshape(2, len(MODES), len(METRICS))
        simulated[i] = drawn
        max_diff = max(max_diff, matched(drawn, expected_draws[i]))
    summary = load(dest / "summary.json")
    assert summary["bootstrap"]["input_index_sha256_little_endian"] == hasher.hexdigest()
    points = values.mean(axis=2)
    historical_path = Path(plan["comparison_reference"]["a_metrics"])
    assert sha(historical_path) == plan["comparison_reference"]["a_metrics_sha256"]
    historical_rows = read_csv(historical_path)
    assert [row["condition"] for row in historical_rows] == list(MODES)
    historical_a = np.array([[float(row[m]) for m in METRICS] for row in historical_rows])
    tables = dict(zip(("A", "A′", "B"), (historical_a, *points), strict=True))
    for row in read_csv(dest / "metrics.csv"):
        matched(tables[row["model"]][MODES.index(row["condition"])], [float(row[m]) for m in METRICS])
    computed = {}
    a_prime, b = points
    ad, bd = simulated[:, 0], simulated[:, 1]
    for i, cond in enumerate(MODES):
        if i:
            for label, table in tables.items():
                sampled = {"A′": ad, "B": bd}.get(label)
                boot = None if sampled is None else sampled[:, i] - sampled[:, 0]
                computed[(label + ": Shuffle − Normal", cond)] = (table[0], table[i], boot)
            computed[("D: (B Shuffle − B Normal) − (A′ Shuffle − A′ Normal)", cond)] = (
                a_prime[i]-a_prime[0], b[i]-b[0], (bd[:, i]-bd[:, 0])-(ad[:, i]-ad[:, 0]))
        else:
            computed[("A′ − A", cond)] = (historical_a[0], a_prime[0], None)
            computed[("B − A", cond)] = (historical_a[0], b[0], None)
        computed[("B − A′", cond)] = (a_prime[i], b[i], bd[:, i]-ad[:, i])
    bounds = {pair: None if v[2] is None else np.quantile(v[2], [0.025, 0.975], axis=0)
              for pair, v in computed.items()}
    effect_rows = read_csv(dest / "effects.csv")
    assert len(effect_rows) == len(computed) * len(METRICS) == 368
    assert len({(row["comparison"], row["condition"], row["metric"]) for row in effect_rows}) == 368
    point_error = 0.0
    interval_error = 0.0
    for row in effect_rows:
        pair = row["comparison"], row["condition"]
        i = METRICS.index(row["metric"])
        left, right, _ = computed[pair]
        l, r = left[i], right[i]
        dif = r-l
        point_error = max(point_error, matched(
            [l, r, dif, 100*dif], [float(row[k]) for k in ("left", "right", "absolute_change", "percentage_point_change")], 1e-11))
        lo_hi = bounds[pair]
        if lo_hi is None:
            assert not row["ci95_low"] and not row["ci95_high"]
        else:
            interval_error = max(interval_error, matched(lo_hi[:, i], [float(row["ci95_low"]), float(row["ci95_high"])]))
        if pair[0].startswith("D:"):
            assert row["relative_change_percent"] == ""
            matched(100 * (r / b[0, i] - l / a_prime[0, i]), float(row["relative_normal_change_gap_pp"]), 1e-10)
        else:
            matched(100*dif/l, float(row["relative_change_percent"]), 1e-10)
    selected = {condition: {m: {label: float(matrix[i, METRICS.index(m)]) for label, matrix in tables.items()}
                            for m in ("hit@20", "ndcg@20")} for i, condition in enumerate(MODES)}
    key_effects = [row for row in effect_rows if row["metric"] in {"hit@20", "ndcg@20"}
                   and (row["comparison"] == "B − A′" or row["comparison"].startswith("D:"))]
    return {"user_metrics_max_abs_errors": exact_user, "comparison_matrix_max_abs_error": comparison_delta,
            "bootstrap_draw_means_max_abs_error": max_diff, "bootstrap_draws": RESAMPLES,
            "paired_index_sha256": hasher.hexdigest(), "effect_rows": len(effect_rows),
            "effect_rows_max_abs_error_including_pp": point_error, "ci_max_abs_error": interval_error,
            "selected_points": selected, "key_effects": key_effects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--job-dir", type=Path, required=True)
    args = parser.parse_args()
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    plan = load(args.plan)
    claim = plan["comparison_reference"]
    baseline = load(Path(claim["b_plan"]))
    assert sha(Path(claim["b_plan"])) == claim["b_plan_sha256"] and baseline["run_commit"] == B_COMMIT
    root, b_root = Path(plan["output_root"]), Path(claim["b_output"])
    source = source_check(plan, baseline)
    marker, terminal = check_terminal(root, args.plan, plan, args.job_dir)
    train, training = train_check(root, b_root, plan, args.job_dir.name)
    values, ranks, coverage, axis, reports, users, targets = generation_check(root, b_root, plan, train, Path(plan["replay_dir"]))
    statistics = statistics_check(root, b_root, marker, plan, values, ranks, axis, users, targets)
    gen = reports[0]
    output = {"status": "PASS_POSTFORMAL_NONAUTHOR", "reviewer": "/root/review", "source": source,
              "terminal": terminal, "training": training,
              "generation": {"coverage": coverage, "user_axis_sha256": axis, "chunks_per_model": 699,
                             "elapsed_seconds": (timestamp(gen["finished_utc"]) - timestamp(gen["utc_start"])).total_seconds(),
                             "peak_reserved_bytes": gen["gpu_peak_reserved_bytes"], "native_attention": gen["attention_runtime"]},
              "cpu_statistics": statistics}
    print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
