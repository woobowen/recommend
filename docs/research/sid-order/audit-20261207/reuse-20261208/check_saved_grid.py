"""Audit saved GRID inputs and outputs using the Python standard library."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import struct


def read_json(path):
    return json.loads(path.read_bytes())


def pin(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def counts(codes):
    groups = Counter(codes)
    return {
        "items": len(codes),
        "unique_full_sids": len(groups),
        "collision_groups": sum(size > 1 for size in groups.values()),
        "collision_items": sum(size for size in groups.values() if size > 1),
    }


def read_assets(directory, split_dir):
    index = read_json(directory / "Instruments.index.json")
    items = read_json(directory / "Instruments.item.json")
    interactions = read_json(directory / "Instruments.inter.json")
    assert set(index) == set(items) == {str(i) for i in range(9922)}
    assert set(interactions) == {str(i) for i in range(24772)}
    letter = [
        tuple(
            int(re.fullmatch(f"<{level}_(\\d+)>", token)[1])
            for level, token in zip("abcd", index[str(i)], strict=True)
        )
        for i in range(len(index))
    ]
    sequences = [interactions[str(i)] for i in range(len(interactions))]
    assert sum(map(len, sequences)) == 206153
    assert all(len(seq) >= 5 and len(seq) == len(set(seq)) for seq in sequences)
    assert {item for seq in sequences for item in seq} == set(range(9922))
    letter_groups = Counter(letter)
    letter_summary = counts(letter)
    letter_summary["test_collision_targets"] = sum(
        letter_groups[letter[seq[-1]]] > 1 for seq in sequences
    )
    assert tuple(letter_summary.values()) == (9922, 9897, 23, 48, 122)

    # The read-only frozen decoder imports standard-library modules at load time.
    decoder = runpy.run_path(str(directory / "data_assets.py"))["records"]
    split_results = {}
    for split in ("training", "evaluation", "testing"):
        path = split_dir / split / "part-00000.tfrecord.gz"
        num_rows = 0
        for i, (record, _) in enumerate(decoder(path)):
            seq = sequences[i]
            expected = {"training": seq[:-2], "evaluation": seq[:-1][-21:], "testing": seq[-21:]}[split]
            assert record == {"user_id": [i], "sequence_data": expected}, (split, i)
            num_rows += 1
        assert num_rows == len(sequences)
        split_results[split] = {"rows": num_rows, "sha256": pin(path)}

    with (directory / "instruments-common-item-map.jsonl").open() as stream:
        mapping = [json.loads(line) for line in stream]
    with (directory / "instruments-common-filtered-grid.jsonl").open() as stream:
        filtered = [json.loads(line) for line in stream]
    with (directory / "instruments-common-refit-grid.jsonl").open() as stream:
        refit = [json.loads(line) for line in stream]
    assert len(mapping) == len(filtered) == len(refit) == len(letter)
    for i, (mapping_row, filtered_row, refit_row) in enumerate(zip(mapping, filtered, refit, strict=True)):
        assert mapping_row["item_id"] == filtered_row["item_id"] == refit_row["item_id"] == i
        assert mapping_row["letter_item_id"] == refit_row["letter_item_id"] == i
        assert mapping_row["asin"] == refit_row["asin"]
    assert len({row["asin"] for row in mapping}) == len(mapping)
    assert len({row["qwen_original_item_id"] for row in mapping}) == len(mapping)
    filtered_codes = [tuple(row["sid"]) for row in filtered]
    refit_codes = [tuple(row["sid"]) for row in refit]
    assert len(set(filtered_codes)) == len(set(refit_codes)) == 9922

    with (directory / "beauty-grid-g3.csv").open(newline="") as stream:
        beauty = list(csv.DictReader(stream))
    for i, row in enumerate(beauty):
        assert int(row["sid_column"]) == int(row["grid_item_id"]) == i
        assert int(row["p5_item_id"]) == i + 1
    assert len(beauty) == len({row["original_item_id"] for row in beauty}) == 12101
    beauty_codes = [tuple(int(row[f"sid_{n}"]) for n in range(1, 5)) for row in beauty]
    assert len(set(beauty_codes)) == len(beauty)
    return sequences, letter, refit_codes, {
        "letter_instruments": letter_summary,
        "letter_split_replay": split_results,
        "common_instruments": {
            "asin_alignment_rows": len(mapping),
            "filtered": counts(filtered_codes),
            "refit": counts(refit_codes),
            "items_changed_filtered_to_refit": sum(old != new for old, new in zip(filtered_codes, refit_codes)),
        },
        "beauty_g3": counts(beauty_codes),
    }


def inspect_candidates(path, sequences, codes, expected_sha):
    digest = hashlib.sha256()
    key_axis = hashlib.sha256()
    metrics = Counter()
    catalog = set(codes)
    duplicate = tied = out = rows = 0
    for_key = ("recall@5", "recall@10", "ndcg@5", "ndcg@10")
    with gzip.open(path, "rb") as stream:
        for i, raw in enumerate(stream):
            digest.update(raw)
            row = json.loads(raw)
            target = tuple(row["target_sid"])
            seq = sequences[i]
            assert row["global_row"] == int(row["user_id"]) == i
            assert row["target_item_id"] == seq[-1] and target == codes[seq[-1]]
            assert row["history_item_ids"] == seq[-21:-1], i
            key_axis.update(f"{i}:{seq[-1]}\n".encode())
            candidates = [tuple(sid) for sid in row["ids"]]
            scores = struct.unpack("<10f", bytes.fromhex(row["scores_f32le"]))
            assert len(candidates) == 10 and all(len(sid) == 4 for sid in candidates)
            assert all(math.isfinite(s) for s in scores)
            duplicate += len(candidates) - len(set(candidates))
            tied += len(set(scores)) < len(scores)
            out += sum(sid not in catalog for sid in candidates)
            matches = [sid == target for sid in candidates]
            total_relevant = sum(matches)
            highest_scores = sorted(scores, reverse=True)
            for key in for_key:
                k = int(key.split("@")[1])
                order = row["native_topk"][key]
                assert len(order) == len(set(order)) == k and set(order) <= set(range(len(scores))), (i, key)
                # Preserve the saved tie order for metric calculation, including ties at the cutoff.
                assert [scores[j] for j in order] == highest_scores[:k], (i, key)
                if key.startswith("recall"):
                    metrics[key] += sum(matches[j] for j in order) / max(1, min(k, total_relevant))
                elif total_relevant:
                    dcg = sum(matches[j] / math.log2(rank + 2) for rank, j in enumerate(order))
                    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, total_relevant)))
                    metrics[key] += dcg / ideal
            rows += 1
    assert rows == len(sequences)
    assert digest.hexdigest() == expected_sha
    return {
        "rows": rows,
        "candidates": rows * 10,
        "raw_sha256": digest.hexdigest(),
        "user_target_axis_sha256": key_axis.hexdigest(),
        "out_of_catalog": out,
        "repeated_sid_slots": duplicate,
        "tied_score_rows": tied,
        "native_recomputed": {key: metrics[key] / rows for key in for_key},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("split_dir", type=Path)
    parser.add_argument("--refit-candidates", action="store_true")
    args = parser.parse_args()
    directory = args.directory
    sequences, letter, refit, result = read_assets(directory, args.split_dir)
    fixed = inspect_candidates(
        directory / "5200-N.jsonl.gz", sequences, letter,
        "e590ed3c833209121bc9cefb79a5707bf117932394eaffd00547b5abe7af3bcc",
    )
    source = read_json(directory / "5200-native.json")[0]
    assert max(abs(value - source[f"test/{key}"]) for key, value in fixed["native_recomputed"].items()) < 1e-7
    result["grid_5200_normal"] = fixed
    if args.refit_candidates:
        reference = read_json(directory / "5700-reference.json")
        result["grid_5700"] = {}
        for condition, snapshot in reference["conditions"].items():
            observation = inspect_candidates(
                directory / f"5700-{condition}-candidates.jsonl.gz",
                sequences, refit, snapshot["candidate_sha256"],
            )
            source = reference["recomputed_summary"]["candidate_metrics"][condition]["metrics"]["native"]
            assert max(abs(value - source[key]) for key, value in observation["native_recomputed"].items()) < 1e-12
            with gzip.open(directory / f"5700-{condition}-per_user_metrics.jsonl.gz", "rb") as stream:
                per_user_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            assert per_user_hash == snapshot["per_user_sha256"]
            observation["original_per_user_sha256"] = per_user_hash
            assert fixed["user_target_axis_sha256"] == observation["user_target_axis_sha256"]
            result["grid_5700"][condition] = observation
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
