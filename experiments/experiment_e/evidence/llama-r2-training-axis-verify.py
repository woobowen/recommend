"""Read-only cross-check of all fixed LLaMA trial rows against the canonical A0 split."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    report = json.loads((run / "identity.json").read_text())
    config = json.loads((run / "effective.json").read_text())
    identities = report["assets"]["data"]
    dataset = {kind: json.loads(Path(value["path"]).read_text()) for kind, value in identities.items()}
    indices = dataset["index"]
    histories = dataset["inter"]
    adapter = Path(report["assets"]["b0_adapter"])
    ids = json.loads((adapter / "added_tokens.json").read_text())
    sizes = Counter(tuple(sid) for sid in indices.values())
    specified = set(report["schedule"])
    provenance = {}
    native_ordinal = 0
    prompt_rng = random.Random(config["seed"])
    for uid, seq in histories.items():
        for target_ordinal in range(1, len(seq) - 2):
            prompt = prompt_rng.randrange(17)
            if native_ordinal in specified:
                item = str(seq[target_ordinal])
                target = indices[item]
                left = max(0, target_ordinal - 20)
                provenance[native_ordinal] = {
                    "train_ordinal": native_ordinal,
                    "user_id": uid,
                    "target_item_id": item,
                    "target_sid": target,
                    "target_token_ids": [ids[part] for part in target],
                    "target_sid_group_size": sizes[tuple(target)],
                    "prompt_variant_id": prompt,
                    "interaction_history_offsets_inclusive": [left, target_ordinal - 1],
                    "training_target_interaction_offset": target_ordinal,
                    "validation_target_interaction_offset": len(seq) - 2,
                    "test_target_interaction_offset": len(seq) - 1,
                    "history_items": list(map(str, seq[left:target_ordinal])),
                }
            native_ordinal += 1
    assert native_ordinal == 131837 and set(provenance) == specified
    rows = [json.loads(line) for line in (run / "candidates.jsonl").read_text().splitlines()]
    counts = Counter()
    for row, expected_row in itertools.zip_longest(rows, report["schedule"]):
        if row is None:
            break
        assert row["row"] == expected_row
        source = provenance[expected_row]
        assert row["target"] == source["target_token_ids"] and row["history_length"] == len(source["history_items"])
        prefix = {}
        repeats = 0
        for sid, logp in zip(row["candidates"], row["old_logp"], strict=True):
            for j, value in enumerate(logp):
                key = tuple(sid[:j+1])
                if key in prefix:
                    assert prefix[key] == value, (row["row"], key, prefix[key], value)
                    repeats += 1
                prefix[key] = value
        source.update(recorded_candidates=len(row["candidates"]), logged_exact_sid_hits=sum(row["reward"]),
                      identical_repeated_prefix_logps=repeats)
        counts["checked_groups"] += 1
        counts["checked_candidates"] += len(row["candidates"])
        counts["repeated_token_prefixes_exactly_equal"] += repeats
        counts["target_sid_collision_groups"] += int(source["target_sid_group_size"] > 1)
    print(json.dumps({"schedule_count": len(specified), "observed_counts": dict(counts),
                      "scope": "All available recorded candidate rows against the fixed preselected native train schedule",
                      "source_run": str(run),
                      "rows": [provenance[i] for i in report["schedule"]]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
