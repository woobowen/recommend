"""Read archive bytes and rederive all 60 inputs without importing project code."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import zipfile

ACTIVE = {"shuffle2": (2, 3), "shuffle3a": (0, 1, 2), "shuffle3b": (1, 2, 3), "shuffle4": (0, 1, 2, 3)}
CORE_ROOT = Path("/home/addaswsw/recommend")
REFERENCE = Path("/home/addaswsw/recommend-support/beauty-ed-repair-20261204/review_staging")
SOURCE = REFERENCE / "references/data/v2/inputs.jsonl"
OLD = CORE_ROOT / "LETTER_Beauty_LLaMA_ED_core_review_20261204.zip"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def records(raw):
    result = {}
    ids = set()
    for line in raw.splitlines(keepends=True):
        row = json.loads(line)
        assert row["row_idx"] not in result and row["user_id"] not in ids
        result[row["row_idx"]] = (row, line)
        ids.add(row["user_id"])
    return result


def draw(active, row, group):
    catalog = list(itertools.permutations(active))
    cutoff = 2**256 - 2**256 % len(catalog)
    for counter in itertools.count():
        token = int(digest(encode(["GRID-LETTER-SHUFFLE-V2", 42, len(active), row, group, counter])), 16)
        if token < cutoff:
            return token % len(catalog), catalog[token % len(catalog)]


def check_record(row, observed, normal, history, mode, archive_sha):
    row_id = row["row_idx"]
    assert observed["row_idx"] == row_id and observed["user_id"] == row["user_id"]
    assert observed["target"] == row["target"] and observed["prompt_id"] == 0
    original = normal["input_token_ids"]
    actual = observed["input_token_ids"]
    assert len(original) == len(actual) == observed["input_nonpadding_tokens"] == row["encoded_length"]
    assert row["visible_history_length"] == len(history)
    assert digest(encode(original)) == row["original_sha256"]
    selected = original.copy()
    perm_ids = []
    if mode != "normal":
        active = ACTIVE[mode]
        for i, block in enumerate(history):
            pick, order = draw(active, row_id, i)
            perm_ids.append(pick)
            for target, source in zip(active, order, strict=True):
                selected[block[target]] = original[block[source]]
        assert row["conditions"][mode] == {
            "input_sha256": digest(encode(selected)),
            "input_changed": selected != original,
            "permutation_ids": perm_ids,
        }
    assert selected == actual
    permutation = observed["shuffle"]
    assert permutation["mode"] == mode and permutation["row_idx"] == row_id
    assert permutation["history_group_count"] == len(history) and permutation["cpu_manifest_sha256"] == archive_sha
    assert permutation["input_changed"] is (actual != original) and permutation["permutation_ids"] == perm_ids
    assert permutation["original_sha256"] == row["original_sha256"]
    assert permutation["shuffled_sha256"] == digest(encode(actual))
    if mode != "normal":
        assert permutation["active_positions"] == list(active)
        assert permutation["protocol"] == "GRID-LETTER-SHUFFLE-V2"
        assert permutation["seed"] == 42 and permutation["identity_policy"] == "allow_identity"
    hist_offsets = {offset for block in history for offset in block}
    hist_mask = [i in hist_offsets for i in range(len(actual))]
    attention_mask = [1] * len(actual)
    positions = list(range(len(actual)))
    assert permutation["attention_mask_sha256"] == row["attention_mask_sha256"] == digest(encode(attention_mask))
    assert permutation["history_sid_mask_sha256"] == digest(encode(hist_mask))
    assert permutation["actual_prefill"] == {
        "input_sha256": digest(encode(actual)),
        "attention_mask_sha256": digest(encode(attention_mask)),
        "history_sid_mask_sha256": digest(encode(hist_mask)),
        "position_ids_sha256": digest(encode(positions)),
        "cache_length": 0, "beam_expansion": 20,
    }
    beam = observed["beam"]
    assert beam["actual_source_ids"] == [actual] and beam["actual_source_masks"] == [attention_mask]
    assert beam["actual_source_positions"] == [positions]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--excerpt", type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(OLD) as core:
        read = lambda name: json.loads(core.read(name))
        spec = read("results/generation/generation-spec.json")
        policy = read("source/lc_rec/beauty_llama_ed/numerical_policy.json")
        metadata = read("evidence/data-replay-audit.original.json")
        inter_path = REFERENCE / "references/data/Beauty/Beauty.inter.json"
        inter = json.loads(inter_path.read_bytes())
        index = read("results/Beauty.index.json")
        assert digest(inter_path.read_bytes()) == spec["binding"]["training"]["assets"]["inter"]["sha256"]
        assert digest(core.read("results/Beauty.index.json")) == spec["binding"]["training"]["assets"]["index"]["sha256"]
        archive = SOURCE.read_bytes()
        archive_sha = digest(archive)
        assert archive_sha == spec["binding"]["replay"] == metadata["manifest_sha256"]
        full_rows = records(archive)
        assert len(full_rows) == 22363
        cohort = set(spec["assignment"]) | set(policy["calibration_users"]) | set(policy["heldout_users"])
        old_rows = records(core.read("results/replay-users.original-lines.jsonl"))
        assert len(old_rows) == len(cohort) and set(old_rows) != cohort
        assert policy["conditions"] == ["normal", *ACTIVE]
        if args.excerpt:
            excerpt = records(args.excerpt.read_bytes())
            assert set(excerpt) == cohort
            assert excerpt == {row: full_rows[row] for row in cohort}
        predictions = {
            mode: records(core.read(f"results/generation/final/{mode}/predictions.rank0.jsonl"))
            for mode in policy["conditions"]
        }
        assert all(list(rows) == spec["assignment"] for rows in predictions.values())
        tokens = metadata["token_ids"]
        sid_vocab = set(tokens.values())
        checked = 0
        for row_id in spec["assignment"]:
            row, _ = full_rows[row_id]
            normal = predictions["normal"][row_id][0]
            items = [str(i) for i in inter[row["user_id"]]]
            assert normal["target_item_id"] == items[-1]
            assert row["target"] == "".join(index[items[-1]])
            expected_blocks = [[tokens[sid] for sid in index[item]] for item in items[:-1][-20:]]
            ids = normal["input_token_ids"]
            offsets = [i for i, tok in enumerate(ids) if tok in sid_vocab]
            assert len(offsets) == 4 * len(expected_blocks)
            history = [offsets[i:i+4] for i in range(0, len(offsets), 4)]
            for block, expected in zip(history, expected_blocks, strict=True):
                assert block == list(range(block[0], block[0] + 4))
                assert [ids[i] for i in block] == expected
            for mode, observations in predictions.items():
                record = observations[row_id][0]
                assert record["target_item_id"] == items[-1]
                check_record(row, record, normal, history, mode, archive_sha)
                checked += 1
        print(json.dumps({
            "archive_sha256": archive_sha,
            "archive_rows": len(full_rows),
            "final": spec["assignment"],
            "calibration": policy["calibration_users"],
            "heldout": policy["heldout_users"],
            "required_union": sorted(cohort),
            "old_same_count_wrong_union_missing": sorted(cohort - old_rows.keys()),
            "old_same_count_wrong_union_extra": sorted(old_rows.keys() - cohort),
            "new_excerpt_exact_original_bytes": bool(args.excerpt),
            "new_excerpt_sha256": digest(args.excerpt.read_bytes()) if args.excerpt else None,
            "real_final_rows_rederived": checked,
        }, indent=2))


if __name__ == "__main__":
    main()
