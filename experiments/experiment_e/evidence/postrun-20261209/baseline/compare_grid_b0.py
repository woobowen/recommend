"""Verify the saved Beauty GRID B0 and compare it with the approved GRID-E run."""

import argparse
from collections import Counter
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct
import zipfile


BASE_DIR = Path(__file__).resolve().parent
ORIGINAL = BASE_DIR / "original"
B0_COMMIT = "a614d9f13871a90c7f4629bf1bf1f7cecfecdee2"
SUPPLEMENT_COMMIT = "86642e8f976b09d695827e0092b3229390232593"
SUPPLEMENT_CODE = "7fed8e2647cc9a97e3df6b86593f28c60f9975b0"
HISTORICAL_PATH = "5seed Results/delivery/runtime_records/beauty/shuffle/seed_42"
SUPPLEMENT_PATH = "Baseline Results/GRID SID Order/Seed 42 Shuffle Supplement/formal-r0/G1"
CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")
OLD_MODES = {"Normal": "unshuffled", "S3a": "shuffle_3", "S4": "shuffle_4"}
PREFIXES = {"S2": 2, "S3b": 1}
DISCOUNTS = tuple(1 / math.log2(rank + 2) for rank in range(10))
NATIVE_TOLERANCE = 1e-8


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_catalog(path, expected_hash):
    assert sha256(path) == expected_hash
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        assert archive.read("semantic_ids/byteorder") == b"little"
        # The pinned tensor stores shape (4, 12101), stride (1, 4), offset 0,
        # and int64 item columns. Inspect bytes without executing the pickle.
        values = list(struct.iter_unpack("<4q", archive.read("semantic_ids/data/0")))
    assert len(set(values)) == len(values) == 12101
    return values


def ranking(row, counts):
    candidates = [tuple(sid) for sid in row["candidate_sid"]]
    target = tuple(row["target_sid"])
    scores = struct.unpack("<10f", bytes.fromhex(row["scores_hex"]))
    assert len(candidates) == 10 and all(len(sid) == 4 for sid in candidates)
    assert all(math.isfinite(score) and 0 <= score <= 1 for score in scores)
    counts["tied_score_rows"] += len(set(scores)) < 10
    counts["duplicate_candidate_slots"] += 10 - len(set(candidates))
    relevant = [candidate == target for candidate in candidates]
    counts["duplicate_relevant_slots"] += max(0, sum(relevant) - 1)
    result = {}
    for k in (5, 10):
        saved = row["topk_indices"][str(k)]
        assert len(saved) == len(set(saved)) == k
        assert all(0 <= index < 10 for index in saved)
        ranked_scores = [scores[index] for index in saved]
        assert ranked_scores == sorted(scores, reverse=True)[:k]
        selected = [relevant[index] for index in saved]
        n_relevant = min(k, sum(relevant))
        result[f"recall@{k}"] = sum(selected) / (n_relevant or 1)
        result[f"ndcg@{k}"] = math.fsum(
            weight for weight, hit in zip(DISCOUNTS, selected) if hit
        ) / (math.fsum(DISCOUNTS[:n_relevant]) or 1)
    return result


def supplement_replay(condition, evaluation, item_sids, expected_users, checksums):
    original = ORIGINAL / "supplement"
    paths = ("candidates.jsonl.gz", "effective_config.yaml", "preflight.json")
    for name in paths:
        assert sha256(original / condition / name) == checksums[f"G1/{condition}/{name}"]
    for name in (f"{condition}.log", f"{condition}.verify.json"):
        assert sha256(original / name) == checksums[f"G1/{name}"]
    expected = read(original / condition / "preflight.json")
    published = read(original / f"{condition}.verify.json")
    prefix = PREFIXES[condition]
    orders = [
        tuple(range(prefix)) + swapped for swapped in itertools.permutations(range(prefix, 4))
    ]
    catalog = set(item_sids)
    digest = hashlib.sha256()
    paired_recall5 = Counter()
    totals = Counter()
    counts = Counter()
    seen_users = set()
    seen_source_rows = set()
    seen_shard_rows = set()
    with gzip.open(original / condition / "candidates.jsonl.gz", "rb") as b0_file, (
        evaluation / f"{condition}.jsonl"
    ).open("rb") as e_file:
        for index, (b0_line, e_line) in enumerate(zip(b0_file, e_file, strict=True)):
            digest.update(b0_line)
            b0 = json.loads(b0_line)
            e = json.loads(e_line)
            assert b0["row"] == index
            user = b0["user_id"]
            assert user not in seen_users
            seen_users.add(user)
            seen_source_rows.add(b0["source_row"])
            seen_shard_rows.add((b0["source_shard"], b0["source_shard_row"]))
            for key in ("user_id", "target_item", "target_sid"):
                assert b0[key] == e[key], (condition, index, key)
            assert item_sids[b0["target_item"]] == tuple(b0["target_sid"])
            history_length = len(e["history_items"])
            assert b0["history_mask"] == [
                [position < history_length] * 4 for position in range(30)
            ]
            assert b0["history_sid"] == [
                list(item_sids[item]) for item in e["history_items"]
            ] + [[-1] * 4] * (30 - history_length)
            assert b0["permutation"][:history_length] == e["shuffle_source_positions"]
            for position, order in enumerate(b0["permutation"]):
                token = f"2026|beauty|{user}|{position}|keep{prefix}_shuffle_suffix"
                number = int.from_bytes(hashlib.sha256(token.encode()).digest(), "big")
                wanted = orders[number % len(orders)] if position < history_length else (0, 1, 2, 3)
                assert tuple(order) == wanted, (condition, index, position)
            counts["candidate_slots"] += len(b0["candidate_sid"])
            counts["invalid_candidate_slots"] += sum(
                tuple(sid) not in catalog for sid in b0["candidate_sid"]
            )
            b0_metrics = ranking(b0, counts)
            totals.update(b0_metrics)
            difference = e["metrics"]["recall@5"] - b0_metrics["recall@5"]
            paired_recall5["gain" if difference > 0 else "loss" if difference < 0 else "unchanged"] += 1
    assert len(seen_users) == len(seen_shard_rows) == expected_users
    assert seen_source_rows == set(range(expected_users))
    assert digest.hexdigest() == published["raw_candidate_sha256"]
    assert digest.hexdigest() == expected["candidate_identity_sha256"]
    recomputed = {key: total / len(seen_users) for key, total in totals.items()}
    assert all(
        math.isclose(value, expected["metrics"][f"test/{key}"], abs_tol=NATIVE_TOLERANCE, rel_tol=0)
        and math.isclose(value, published["retrieval_metrics"][f"test/{key}"],
                         abs_tol=NATIVE_TOLERANCE, rel_tol=0)
        for key, value in recomputed.items()
    )
    assert expected["train_seed"] == 42 and expected["eval_seed"] == 2026
    assert expected["model"] == "G1" and expected["native_class"] == "codex.plan_v1_1.protocol.ShuffleModel"
    assert expected["users"] == expected_users and expected["full_test"]
    return expected, {
        "users": len(seen_users),
        "unique_source_rows": len(seen_source_rows),
        "matched_GRID_E_users_targets_histories_masks_and_permutations": len(seen_users),
        "candidate_metrics": recomputed,
        "candidate_counts": dict(counts),
        "raw_sha256": digest.hexdigest(),
        "compressed_sha256": checksums[f"G1/{condition}/candidates.jsonl.gz"],
        "paired_recall_at_5_rows": dict(paired_recall5),
        "native_max_abs_error": max(
            abs(value - expected["metrics"][f"test/{key}"]) for key, value in recomputed.items()
        ),
    }


def comparisons(baseline, result):
    result_by_condition = {}
    for condition in CONDITIONS:
        cell = {}
        for metric in baseline[condition]:
            prior = baseline[condition][metric]
            current = result[condition][metric]
            entry = {"b0": prior, "e": current, "e_minus_b0": current - prior}
            if condition != "Normal" and metric != "loss":
                b0_normal = baseline["Normal"][metric]
                e_normal = result["Normal"][metric]
                b0_drop = b0_normal - prior
                e_drop = e_normal - current
                entry.update(
                    b0_drop=b0_drop, b0_drop_ratio=b0_drop / b0_normal,
                    e_drop=e_drop, e_drop_ratio=e_drop / e_normal,
                    drop_change=e_drop - b0_drop,
                    drop_ratio_change=e_drop / e_normal - b0_drop / b0_normal,
                )
            cell[metric] = entry
        result_by_condition[condition] = cell
    return result_by_condition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-output", type=Path, required=True)
    args = parser.parse_args()
    evaluation = args.grid_output / "evaluation"
    production = read(args.grid_output / "train/identity.json")["assets"]
    effective = read(args.grid_output / "train/effective.json")
    historical = ORIGINAL / "historical"
    supplement = ORIGINAL / "supplement"
    provenance = read(historical / "input_provenance.json")
    initial = read(historical / "stage_result.json")
    binding_file = supplement / "G1.binding.json"
    binding = read(binding_file)
    checksums = {
        file: digest for digest, file in (
            line.split(maxsplit=1) for line in (supplement / "server-sha256.txt").read_text().splitlines()
        )
    }
    for condition in PREFIXES:
        assert sha256(binding_file) == checksums[f"G1/{condition}/binding.json"]
    assert initial["dataset"] == provenance["dataset"] == production["dataset"].casefold() == "beauty"
    assert initial["train_seed"] == provenance["train_seed"] == effective["seed"] == 42
    assert initial["eval_seed"] == provenance["eval_seed"] == production["shuffle_seed"] == 2026
    assert production["source_commit"] == B0_COMMIT
    checkpoint = initial["checkpoint_sha256"]
    assert checkpoint == binding["files"][binding["checkpoint"]] == production["checkpoint"]["sha256"]
    assert initial["checkpoint"].endswith("step=006500.ckpt") and production["checkpoint"]["step"] == 6500
    sid = provenance["inputs"]["semantic_ids"]["sha256"]
    assert sid == binding["files"][binding["sid"]] == production["semantic_ids"]["sha256"]
    assert sha256(historical / "source_manifest.json") == binding["source_manifest"]["sha256"]
    assert sha256(historical / "effective_config.yaml") == binding["files"][binding["config"]]
    data_files = {
        key.removeprefix("original_assets/data/amazon_data/beauty/"): value
        for key, value in provenance["data_files"].items()
    }
    assert data_files == production["verified_files"] and len(data_files) == 549
    test_files = {Path(key).name: digest for key, digest in data_files.items() if key.startswith("testing/")}
    supplement_test_files = {
        Path(key).name: digest for key, digest in binding["files"].items() if "/testing/" in key
    }
    assert test_files == supplement_test_files and test_files
    item_sids = read_catalog(historical / "semantic_ids.pt", sid)
    e_metrics = read(evaluation / "summary.json")
    expected_users = binding["expected_users"]
    assert expected_users == 22363 and set(e_metrics) == set(CONDITIONS)
    assert all(values["users"] == expected_users for values in e_metrics.values())
    baseline = {}
    source_details = {}
    replay = {}
    for condition in CONDITIONS:
        if condition in OLD_MODES:
            mode = OLD_MODES[condition]
            file = historical / f"test_{mode}.json"
            original = read(file)
            assert original == initial["test_metrics"][mode] and original["full_test_set"]
            assert original["checkpoint_sha256"] == checkpoint
            assert original["train_seed"] == 42 and original["eval_seed"] == 2026
            metrics = original["metrics"][0]
            source = {
                "commit": B0_COMMIT, "path": f"{HISTORICAL_PATH}/{file.name}",
                "sha256": sha256(file), "mode": mode,
                "verification_scope": "native full-test aggregate; saved whole-axis ranked candidates unavailable",
            }
        else:
            original, replay[condition] = supplement_replay(
                condition, evaluation, item_sids, expected_users, checksums
            )
            assert original["checkpoint_sha256"] == checkpoint
            metrics = original["metrics"]
            source = {
                "commit": SUPPLEMENT_COMMIT, "path": f"{SUPPLEMENT_PATH}/{condition}/preflight.json",
                "sha256": sha256(supplement / condition / "preflight.json"),
                "mode": "keep2_shuffle_suffix" if condition == "S2" else "keep1_shuffle_suffix",
                "execution": "formal-7fed8e2647cc-r0/G1", "execution_commit": SUPPLEMENT_CODE,
                "verification_scope": "all rows, full-axis retrieval replay; native aggregate loss",
            }
        assert len(metrics) == 5
        baseline[condition] = {key.removeprefix("test/"): value for key, value in metrics.items()}
        source_details[condition] = source
    print(json.dumps({
        "baseline": baseline,
        "baseline_source_by_condition": source_details,
        "B0_identity": {
            "run": "sid_order_5seed_v1/beauty/shuffle/seed_42",
            "dataset": "beauty", "architecture": "ordinary GRID encoder-decoder",
            "train_seed": 42, "shuffle_seed": 2026, "best_step": 6500,
            "terminal_step": initial["global_step"], "checkpoint_sha256": checkpoint,
            "sid_sha256": sid, "unique_sids": len(set(item_sids)),
            "matched_input_file_count": len(data_files),
            "matched_test_partition_count": len(test_files), "test_users": expected_users,
            "source_signature": production["source_signature"],
        },
        "supplement_replay": replay,
        "paired_comparison": comparisons(baseline, e_metrics),
        "limits": [
            "Metrics compare one shared seed and fixed test population.",
            "Test loss comes from each recorded evaluation; beam-only rows lack logits or batch losses.",
            "B0 Normal/S3a/S4 originals support aggregate comparison; paired per-user candidate replay is "
            "available for S2 and S3b.",
            "GRID B0 did not train with the IPA candidate objective and has no comparable IPA reward trace.",
        ],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
