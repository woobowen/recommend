#!/usr/bin/env python3
"""Check the fixed A0 B0 outputs and pair their rows with the saved E test inputs."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


MODES = dict(zip(("normal", "shuffle2", "shuffle3a", "shuffle3b", "shuffle4"),
                 ("Normal", "S2", "S3a", "S3b", "S4")))
A0_EXECUTION = "4c6a83d9ba42dc2fe737792759e410ef1874da76"
V2_EXECUTION = "e2f54ebd2d7709821de1071693f91644f5ed9a30"
USERS = 24772
BEAMS = 20


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, receipt):
    assert path.stat().st_size == receipt["bytes"], path
    assert sha(path) == receipt["sha256"], path


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def bindings(root, manifest):
    historical = root / "historical"
    server = root / "server"
    a0_receipt = read(historical / "A0-original-status-receipts.json")
    a0 = a0_receipt["best_selection"]
    effective_e = read(server / "e-llama-effective-eval.json")
    identity_e = effective_e["data_identity"]
    assert effective_e["split"] == "test" and effective_e["requested_limit"] is None
    assert effective_e["dtype"] == "bfloat16" and effective_e["quantized"] is False
    assert a0["completed_training_step"] == a0["loaded_best_checkpoint_step"] == identity_e["b0_step"] == 8240
    assert a0["run_commit"] == identity_e["b0_execution_commit"] == A0_EXECUTION
    assert a0["adapter_sha256"] == identity_e["b0_adapter_files"]["adapter_model.bin"]["sha256"]
    assert identity_e["shuffle_commit"] == V2_EXECUTION
    assert effective_e["shuffle_seed"] == 42 and effective_e["max_history_items"] == 20
    assert sha(historical / "source/shuffle-v2-core.py") == effective_e["evaluation_source_sha256"]["core.py"]
    assert sha(historical / "source/exact-projection-exporter.py") == manifest["review_exporter_sha256"]
    assert read(historical / "cce-raw-audit.json")["official_cce_sha256"] == effective_e["evaluation_source_sha256"]["official_cce.py"]
    protocol_fields = ("prompt_id", "num_beams", "num_return_sequences", "max_new_tokens", "early_stopping", "filter_items")
    expected_dtypes = {"torch.float32": 448, "torch.bfloat16": 2}
    original_a0 = server / "a0-normal-20261111/letter-a0-20261112-normal-det-seed42-r0/test"
    original_metrics = read(original_a0 / "metrics.json")
    binding_rows = []
    for mode, condition in MODES.items():
        current = server / f"letter-shuffle-v2-20261120/cpu-eval-{mode}-r0/summary.json"
        published = historical / f"evaluation/{mode}/summary.json"
        assert current.read_bytes() == published.read_bytes(), mode
        summary = read(published)
        assert summary["prediction_run_commit"] == (A0_EXECUTION if mode == "normal" else V2_EXECUTION)
        assert summary["evaluation_source_sha256"]["official_cce.py"] == effective_e["evaluation_source_sha256"]["official_cce.py"]
        if mode == "normal":
            assert all(abs(summary["metrics"][key] - value) <= 1e-13 for key, value in original_metrics["metrics"].items())
        rank_files = [original_a0 / f"rank{i}.json" for i in range(2)] if mode == "normal" else [
            historical / f"generation/{mode}/test/rank0.json"]
        for file, source in zip(rank_files, manifest["research_prediction_sources"][mode], strict=True):
            rank = read(file)
            gen = rank["generation"]
            assert rank["completed_users"] == source["rows"] and rank["rank"] == source["rank"]
            assert rank["assignment_sha256"] == source["assignment_sha256"]
            assert {key: gen[key] for key in protocol_fields} == {key: effective_e[key] for key in protocol_fields}
            assert gen["base_dtype"].startswith("BF16, unquantized") and gen["per_rank_batch_size"] == 1
            assert gen["oom_beam_reduction"] is False
            assert rank["model"]["revision"] == identity_e["base_revision"]
            assert rank["model"]["config_sha256"] == identity_e["base_config_sha256"]
            assert rank["data_identity"] == identity_e["data"]
            assert rank["author_sources"]["evaluate.py"]["sha256"] == effective_e["evaluation_source_sha256"]["evaluate.py"]
            assert all(rank["adapter_files"][name] == value for name, value in identity_e["b0_adapter_files"].items())
            tensor_checks = rank["strict_adapter_reload"]["tensor_checks"].values()
            assert Counter(tensor["loaded_dtype"] for tensor in tensor_checks) == expected_dtypes
            assert Counter(tensor["saved_dtype"] for tensor in tensor_checks) == {"torch.bfloat16": 450}
            assert all(tensor["finite_and_exact_after_explicit_dtype_conversion"] for tensor in tensor_checks)
            if mode != "normal":
                assert rank["shuffle"]["seed"] == 42
                assert rank["shuffle"]["identity_policy"] == "allow_identity"
                assert rank["shuffle"]["active_positions"] == {
                    "shuffle2": [2, 3], "shuffle3a": [0, 1, 2], "shuffle3b": [1, 2, 3], "shuffle4": [0, 1, 2, 3]
                }[mode]
            binding_rows.append({
                "condition": condition, "rank": rank["rank"], "world_size": rank["world_size"],
                "started_utc": rank["started_utc"], "finished_utc": rank["finished_utc"],
                "rows": source["rows"], "prediction_source": source,
                "server_summary_sha256": sha(current),
                "cpu_evaluation_commit": summary["evaluation_run_commit"],
                "gpu_execution_commit": rank["RUN_COMMIT"],
            })
    return {"best_selection": a0, "prediction_and_summary_bindings": binding_rows,
            "original_a0_job": a0_receipt["pipeline"]["job_id"],
            "original_a0_job_start_utc": a0_receipt["pipeline"]["started_utc"],
            "original_a0_job_stop_utc": a0_receipt["pipeline"]["ended_utc"],
            "base_revision": identity_e["base_revision"], "adapter_file_identities": identity_e["b0_adapter_files"],
            "b0_generation_loaded_adapter_tensors_by_dtype": expected_dtypes,
            "e_generation_loaded_adapter_tensors_by_dtype": effective_e["adapter_dtypes"],
            "data_identities": identity_e["data"],
            "evaluator_source_sha256": effective_e["evaluation_source_sha256"]}


def get_array(directory, manifest, name):
    path = directory / (name + ".npy")
    receipt = manifest["array_files"][path.name]
    verify(path, receipt)
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    assert list(data.shape) == receipt["shape"] and data.dtype.str == receipt["dtype"]
    return data


def paired_inputs(path, inputs, lengths, padding, users, interactions, index):
    counts = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for condition_no, condition in enumerate(MODES.values()):
            seen = set()
            for line in stream:
                row = json.loads(line)
                if "end_of_stream" in row:
                    assert row["end_of_stream"] == f"test/{condition}", row["end_of_stream"]
                    assert row["rows"] == len(seen) == USERS
                    counts.append({
                        "condition": condition, "user_target_and_input_token_rows_exactly_equal": len(seen),
                        "e_raw_predictions_sha256": row["original_sha256"],
                    })
                    break
                i = row["row_idx"]
                assert 0 <= i < USERS and i not in seen, (condition, i)
                seen.add(i)
                user = users[i]
                target = str(interactions[user][-1])
                assert (row["user_id"], row["target_item_id"], row["target"]) == (user, target, "".join(index[target]))
                length = lengths[condition_no, i]
                saved = inputs[condition_no, i]
                assert np.all(saved[length:] == padding)
                assert row["input_token_ids"] == saved[:length].tolist(), (condition, i, "input tokens")
                assert row["attention_mask"] == [1] * length, (condition, i, "attention mask")
    assert len(counts) == 5
    return counts


def means(values, group_sizes, target_groups):
    found = values.any(axis=1)
    first = values.argmax(axis=1)
    prefix_counts = np.take_along_axis(group_sizes.cumsum(axis=1) - group_sizes, first[:, None], axis=1).ravel()
    discount = np.array([1.0 / math.log(i + 2, 2) for i in range(BEAMS)])
    metrics = {}
    for k in (1, 5, 10, 20):
        metrics[f"hit@{k}"] = values[:, :k].any(axis=1).mean()
        if k == 1:
            continue
        metrics[f"ndcg@{k}"] = (values[:, :k] * discount[:k]).sum(axis=1).mean()
        metrics[f"mrr@{k}"] = np.where(found & (first < k), 1.0 / (first + 1), 0).mean()
        credited_items = np.where(found, np.minimum(target_groups, np.maximum(k - prefix_counts, 0)), 0)
        metrics[f"ItemHit@{k}"] = (credited_items / target_groups).mean()
        gains = np.zeros(USERS)
        for offset in range(1, int(target_groups.max()) + 1):
            gains += np.where(credited_items >= offset, 1 / np.log2(prefix_counts + offset + 1), 0)
        metrics[f"ItemNDCG@{k}"] = (gains / target_groups).mean()
    return {k: float(v) for k, v in metrics.items()}


def check(root, assets, e_test):
    historic = root / "historical"
    projection = root / "projection"
    manifest = read(historic / "review-export-manifest.json")
    assert list(MODES) == manifest["conditions_axis"]
    for part in ("index", "inter"):
        name = f"Instruments.{part}.json"
        verify(assets / name, manifest["fixed_inputs"][name])
    index, inter = (read(assets / f"Instruments.{part}.json") for part in ("index", "inter"))
    users = list(inter)
    assert hashlib.sha256(pack(users)).hexdigest() == manifest["user_axis_sha256"]
    assert len(users) == USERS
    tokens = sorted({token for sid in index.values() for token in sid})
    vocabulary = dict(enumerate(tokens, start=32000))
    assert len(vocabulary) == 918
    group_by_sid = Counter("".join(x) for x in index.values())
    targets = ["".join(index[str(inter[user][-1])]) for user in users]
    target_groups = np.array([group_by_sid[x] for x in targets])
    assert len(group_by_sid) == 9897 and len(index) == 9922 and sum(x > 1 for x in group_by_sid.values()) == 23
    dictionary_path = projection / manifest["beam_dictionary"]["path"]
    verify(dictionary_path, manifest["beam_dictionary"])
    dictionary = read(dictionary_path)
    for sid, raw_suffix, ids, eos in dictionary:
        assert sid == raw_suffix.strip().replace(" ", "") == "".join(vocabulary[t] for t in ids[:4])
        assert ids[4] == 2 and eos == 4 and len(ids) == 5
    beam_sids = np.array([x[0] for x in dictionary])
    assert len(beam_sids) == len(set(beam_sids)) == manifest["beam_dictionary"]["rows"]
    code_group_sizes = np.array([group_by_sid.get(sid, 0) for sid in beam_sids])
    beams, scores, source_ranks, source_lines, saved_order, saved_relevance, inputs, lengths = (
        get_array(projection, manifest, name) for name in (
            "beam_dictionary_indices", "sequence_scores", "source_rank", "source_line_zero_based",
            "sorted_generation_order", "ranked_relevance", "input_token_ids", "input_nonpadding_tokens",
        ))
    assert beams.shape == scores.shape == (5, USERS, BEAMS)
    assert np.isfinite(scores).all() and beams.max() < len(beam_sids)
    with (historic / "metrics.csv").open(newline="") as file:
        published = {row["condition"]: row for row in csv.DictReader(file)}
    conditions = {}
    for i, (mode, condition) in enumerate(MODES.items()):
        for source in manifest["research_prediction_sources"][mode]:
            rank_part = source_lines[i][source_ranks[i] == source["rank"]]
            assert np.array_equal(np.sort(rank_part), np.arange(source["rows"])), (mode, source["rank"])
        order = np.argsort(-scores[i], axis=1, kind="stable")
        assert np.array_equal(order, saved_order[i]), mode
        ranked = np.take_along_axis(beams[i], order, axis=1)
        values = beam_sids[ranked] == np.array(targets)[:, None]
        assert np.array_equal(values, saved_relevance[i]), mode
        groups = code_group_sizes[ranked]
        anomalies = {
            "users": USERS, "candidates": USERS * BEAMS,
            "invalid": int((groups == 0).sum()),
            "duplicates": int((np.diff(np.sort(ranked, axis=1), axis=1) == 0).sum()),
            "colliding": int((groups > 1).sum()),
        }
        assert anomalies == manifest["candidate_coverage"][mode], (mode, anomalies)
        recalculated = means(values, np.maximum(groups, 1), target_groups)
        raw_digits = {k: v for k, v in published[mode].items() if k != "condition"}
        metrics = read(historic / f"evaluation/{mode}/summary.json")["metrics"]
        assert {k: float(v) for k, v in raw_digits.items()} == metrics
        maxdiff = max(abs(recalculated[k] - metrics[k]) for k in metrics)
        assert maxdiff <= 1e-13, (mode, maxdiff)
        conditions[condition] = {
            "source_condition": mode, "metrics": metrics, "anomalies": anomalies,
            "targets_with_colliding_sid": int((target_groups > 1).sum()),
            "sid_hit_users": {str(k): int(values[:, :k].any(axis=1).sum()) for k in (1, 5, 10, 20)},
            "max_absolute_difference_after_recompute": maxdiff,
        }
    result = {
        "status": "PASS", "model": "LETTER Instruments A0 B0", "seed": 42, "best_step": 8240,
        "condition_results": conditions, "user_axis_sha256": manifest["user_axis_sha256"],
        "matching_e_inputs": paired_inputs(e_test, inputs, lengths, manifest["input_storage_padding"], users, inter, index),
        "runtime_and_published_source_bindings": bindings(root, manifest),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path(__file__).parent)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--e-test-projection", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.baseline, args.assets_root, args.e_test_projection)
    with (args.baseline / "b0-metrics.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        columns = list(result["condition_results"]["Normal"]["metrics"])
        writer.writerow(["condition", "test_users", *columns])
        for condition, row in result["condition_results"].items():
            writer.writerow([condition, row["anomalies"]["users"], *[row["metrics"][k] for k in columns]])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
