#!/usr/bin/env python3
"""CPU-only all-record audit of the E-LLaMA test and six validation streams."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
OUTPUT = RAW / "output/llama"
CONDS = {"Normal": (), "S2": (2, 3), "S3a": (0, 1, 2), "S3b": (1, 2, 3), "S4": (0, 1, 2, 3)}
MODES = {"S2": "shuffle2", "S3a": "shuffle3a", "S3b": "shuffle3b", "S4": "shuffle4"}
PERMS = {n: list(itertools.permutations(range(n))) for n in (2, 3, 4)}


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def draw(size, row, visible):
    choices = PERMS[size]
    limit = (1 << 256) // len(choices) * len(choices)
    for counter in itertools.count():
        key = ["GRID-LETTER-SHUFFLE-V2", 42, size, row, visible, counter]
        value = int(sha(canonical(key)), 16)
        if value < limit:
            return choices[value % len(choices)], counter


def positional_audit(row, original, history, active, condition):
    index = row["row_idx"]
    tokens, mask = row["input_token_ids"], row["attention_mask"]
    sh = row["shuffle"]
    before, original_mask = original
    assert len(before) == len(tokens) == len(mask) and mask == original_mask
    assert set(mask) <= {0, 1}
    assert sh["row_idx"] == index and sh["seed"] == 42
    assert sh["history_group_count"] == len(history)
    assert sh["original_sha256"] == sha(canonical(before))
    assert sh["shuffled_sha256"] == sha(canonical(tokens))
    assert sh["attention_mask_sha256"] == sha(canonical(mask))
    assert sh["input_changed"] == (tokens != before)
    positions = [i for i, token in enumerate(before) if token in SID_IDS]
    assert len(positions) == len(history) * 4
    expected = before.copy()
    changed = rejected = 0
    for visible, item in enumerate(history):
        pos = positions[visible * 4:visible * 4 + 4]
        old = [TOKEN[s] for s in INDEX[item]]
        assert pos == list(range(pos[0], pos[0] + 4)) and all(mask[i] for i in pos)
        assert [before[i] for i in pos] == old
        if active:
            relative, counter = draw(len(active), index, visible)
            for offset, destination in enumerate(active):
                expected[pos[destination]] = old[active[relative[offset]]]
            changed += relative != tuple(range(len(active)))
            rejected += counter
    assert tokens == expected
    if active:
        assert sh["protocol"] == "GRID-LETTER-SHUFFLE-V2" and sh["mode"] == MODES[condition]
        assert sh["identity_policy"] == "allow_identity" and sh["active_positions"] == list(active)
    else:
        assert sh["protocol_version"] == "GRID-LETTER-SHUFFLE-V1" and sh["shuffle_n"] == 0
        assert all(sh[k] for k in ("nonhistory_unchanged", "attention_mask_unchanged", "sid_multiset_conserved"))
    return changed, rejected


def score_row(row):
    generation = row["candidates"]
    assert len(generation) == 20 and [c["generation_order"] for c in generation] == list(range(20))
    scores = [c["sequence_score"] for c in generation]
    assert all(math.isfinite(x) for x in scores)
    target = row["target"]
    sids = []
    for candidate in generation:
        decoded = candidate["raw_decoded"].rsplit("Response:", 1)[-1].strip().replace(" ", "")
        emitted = candidate["generated_token_ids"]
        assert emitted[4] == 2 and set(emitted[5:]) <= {0, 2}
        assert all(symbol in POSITION[i] for i, symbol in enumerate(emitted[:4]))
        assert decoded == candidate["sid"] == "".join(REVERSE[t] for t in emitted[:4])
        sids.append(decoded)
    order = sorted(range(20), key=scores.__getitem__, reverse=True)
    ranked = [sids[i] for i in order]
    relevance = [int(sid == target) for sid in ranked]
    assert row["sorted_generation_order"] == order and row["relevance"] == relevance
    first = relevance.index(1) if any(relevance) else None
    count = GROUP[target]
    assert row["target_group_size"] == count
    expanded = sum(GROUP.get(sid, 1) for sid in ranked[:first]) if first is not None else 20
    result = {f"hit@{k}": float(any(relevance[:k])) for k in (1, 5, 10, 20)}
    for k in (5, 10, 20):
        result[f"ndcg@{k}"] = sum(v / math.log(i + 2, 2) for i, v in enumerate(relevance[:k]))
        result[f"mrr@{k}"] = 1 / (first + 1) if first is not None and first < k else 0.0
        usable = min(count, max(0, k - expanded))
        result[f"ItemHit@{k}"] = usable / count
        result[f"ItemNDCG@{k}"] = sum(1 / math.log2(expanded + i + 2) for i in range(usable)) / count
    assert result == row["metrics"], (row["row_idx"], result, row["metrics"])
    anomaly = {
        "invalid_complete_sid_candidates": sum(sid not in GROUP for sid in ranked),
        "duplicate_candidate_occurrences": 20 - len(set(ranked)),
        "colliding_sid_candidate_occurrences": sum(GROUP.get(sid, 0) > 1 for sid in ranked),
        "targets_with_colliding_sid": int(count > 1),
    }
    return result, anomaly


def load_axes():
    index_path = RAW / "inputs/Instruments.index.json"
    inter_path = RAW / "inputs/Instruments.inter.json"
    token_path = RAW / "inputs/added_tokens.json"
    axis_path = RAW / "frozen-source/validation-llama.json"
    identity = read(OUTPUT / "evaluation/effective_eval.json")["data_identity"]
    for path, receipt in (
        (index_path, identity["data"]["index"]),
        (inter_path, identity["data"]["inter"]),
        (token_path, identity["b0_adapter_files"]["added_tokens.json"]),
    ):
        assert sha(path.read_bytes()) == receipt["sha256"]
    assert sha(axis_path.read_bytes()) == read(OUTPUT / "selected.json")["axis_sha256"]
    return read(index_path), list(read(inter_path).items()), read(token_path), read(axis_path)["rows"]


def digest_row(row):
    prefix = row.pop("decoded_prefix")
    for candidate in row["candidates"]:
        candidate["raw_decoded"] = prefix + candidate.pop("decoded_tail")
    # The exact original JSONL serializer of the frozen worker.
    return json.dumps(row, ensure_ascii=False, allow_nan=False).encode() + b"\n"


def audit():
    runner = read(RAW / "status.json")
    artifacts = {a["path"]: a for a in runner["artifacts"]}
    original_test = {}
    results = {}
    stages = [*(f"test/{condition}" for condition in CONDS),
              *(f"validation/{step:06d}" for step in range(64, 385, 64))]
    with gzip.open(ROOT / "predictions/letter.jsonl.gz", "rb") as source:
        for stage in stages:
            kind, name = stage.split("/")
            test = kind == "test"
            condition = name if test else "Normal"
            directory = f"evaluation/{name}" if test else f"validation-{name}/Normal"
            expected_users = len(USERS) if test else len(VALIDATION)
            offset = 1 if test else 2
            metrics = defaultdict(list)
            anomalies = Counter()
            scope = Counter()
            times = []
            digest = hashlib.sha256()
            size = 0
            seen = set()
            for position in range(expected_users):
                row = json.loads(next(source))
                line = digest_row(row)
                digest.update(line)
                size += len(line)
                index = position if test else VALIDATION[position]["row_idx"]
                uid, interactions = USERS[index]
                target = str(interactions[-offset])
                history = list(map(str, interactions[-offset - 20:-offset]))
                assert uid not in seen
                seen.add(uid)
                assert (row["row_idx"], row["user_id"], row["target_item_id"], row["target"],
                        row["history_item_ids"]) == (index, uid, target, "".join(INDEX[target]), history)
                current = (row["input_token_ids"], row["attention_mask"])
                if test and condition == "Normal":
                    original_test[index] = current
                if not test:
                    assert current[0] == VALIDATION[position]["input_token_ids"]
                original = original_test[index] if test else current
                changed, rejected = positional_audit(row, original, history, CONDS[condition], condition)
                scope.update(visible_history_occurrences=len(history), nonidentity_permutations=changed,
                             identity_permutations=len(history) - changed,
                             rejection_draws=rejected, changed_user_inputs=int(row["shuffle"]["input_changed"]))
                row_metrics, row_anomalies = score_row(row)
                for k, v in row_metrics.items():
                    metrics[k].append(v)
                anomalies.update(row_anomalies)
                times.append(row["generation_seconds"])
            marker = json.loads(next(source))
            artifact = artifacts[f"output/llama/{directory}/predictions.jsonl"]
            assert marker["end_of_stream"] == stage and marker["rows"] == expected_users
            assert size == marker["original_bytes"] == artifact["bytes"]
            assert digest.hexdigest() == marker["original_sha256"] == artifact["sha256"]
            native = read(OUTPUT / directory / "metrics.json")
            sums = {k: math.fsum(v) for k, v in metrics.items()}
            aggregate = {k: v / expected_users for k, v in sums.items()}
            assert all(native[k] == v for k, v in aggregate.items())
            assert native["users"] == len(seen) and native["candidates"] == len(seen) * 20
            assert native["anomalies"] == anomalies and native["generation_seconds"] == math.fsum(times)
            results[stage] = {"official_metrics": native, "recomputed_metric_sums": sums,
                              "unique_users": len(seen), "shuffle_audit": dict(scope),
                              "exact_original_jsonl": marker}
            print(stage, len(seen), native["hit@5"], digest.hexdigest(), flush=True)
        assert not source.read()
    return results


def write_tables(results):
    derived = ROOT / "derived"
    (derived / "llama-recomputation.json").write_text(json.dumps(results, indent=2) + "\n")
    selected = read(OUTPUT / "selected.json")
    test, valid = [], []
    for label, record in results.items():
        kind, suffix = label.split("/")
        native = record["official_metrics"]
        prefix = {"condition": suffix, "checkpoint_step": selected["best"]["step"]} if kind == "test" else {
            "condition": "Normal", "checkpoint_step": int(suffix), "selected": int(suffix) == selected["best"]["step"]}
        counts = {f"{k}_count": int(v) for k, v in record["recomputed_metric_sums"].items() if k.startswith("hit@")}
        entry = {**prefix, **{k: v for k, v in native.items() if k != "anomalies"}, **native["anomalies"], **counts}
        (test if kind == "test" else valid).append(entry)
    best = max(valid, key=lambda row: (row["hit@5"], -row["checkpoint_step"]))
    assert best["checkpoint_step"] == selected["best"]["step"] and best["hit@5"] == selected["best"]["score"]
    for name, rows in (("llama-test", test), ("llama-validation", valid)):
        with (derived / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Place the audit bundle at its original directory layout and run this script without arguments.")
    INDEX, USERS, TOKEN, VALIDATION = load_axes()
    REVERSE = {number: symbol for symbol, number in TOKEN.items()}
    SID_IDS = set(REVERSE)
    GROUP = Counter("".join(sid) for sid in INDEX.values())
    POSITION = [set(TOKEN[sid[i]] for sid in INDEX.values()) for i in range(4)]
    assert (len(USERS), len(INDEX), len(GROUP), sum(v > 1 for v in GROUP.values()), len(VALIDATION)) == (
        24772, 9922, 9897, 23, 512)
    write_tables(audit())
