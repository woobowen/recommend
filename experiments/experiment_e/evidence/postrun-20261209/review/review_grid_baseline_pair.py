"""Non-author comparison of original suffix baseline rows and GRID-E rows."""

import argparse
import gzip
import hashlib
from itertools import zip_longest
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def output(path):
    with path.open("rb") as stream:
        for record in stream:
            yield json.loads(record)


def main(root, input_extract, formal, baseline):
    projected = output(input_extract)
    catalog = next(projected)["value"]
    assert catalog["sha256"] == "d41adcfb22a9a47d5e0424c068f4c74f33cc9fdbaf5db08540fbfa0e3d720e18"
    sid = catalog["item_to_sid"]
    sources = {name: value for name, value in next(projected)["value"].items() if name.startswith("testing/")}
    binding = load(baseline / "G1.binding.json")
    recorded = {name.rsplit("/", 2)[-2] + "/" + name.rsplit("/", 1)[-1]: value
                for name, value in binding["files"].items() if "/testing/" in name}
    assert sources == recorded and len(sources) == 175
    assertion_count = 0
    changes = {}
    for condition in ("S2", "S3b"):
        directory = baseline / condition
        preflight = load(directory / "preflight.json")
        assert preflight["train_seed"] == 42 and preflight["eval_seed"] == 2026 and preflight["full_test"]
        assert preflight["checkpoint_sha256"] == "177e56c9cb45cf7cbd6afa98ad3db7c64a99ac9505cd002fad4d68a57879478c"
        condition_path = formal / f"{condition}.jsonl"
        digest = hashlib.sha256(condition_path.read_bytes()).hexdigest()
        assert digest == root["test"][condition]["sha256"]
        matched_positions = 0
        with gzip.open(directory / "candidates.jsonl.gz", "rb") as stream:
            compare = zip_longest(map(json.loads, stream), output(condition_path))
            for index, (historic, current) in enumerate(compare):
                assert historic and current and index == historic["row"]
                assert historic["user_id"] == current["user_id"]
                assert historic["target_item"] == current["target_item"]
                assert historic["target_sid"] == current["target_sid"] == sid[current["target_item"]]
                length = len(current["history_items"])
                assert historic["history_sid"][:length] == [sid[item] for item in current["history_items"]]
                assert historic["history_mask"][:length] == [[True] * 4] * length
                assert all(not any(mask) for mask in historic["history_mask"][length:])
                valid_perms = historic["permutation"][:length]
                assert valid_perms == current["shuffle_source_positions"]
                assert all(order == [0, 1, 2, 3] for order in historic["permutation"][length:])
                matched_positions += length
                assertion_count += 1
        assert index + 1 == preflight["users"] == 22_363
        changes[condition] = {"users": index + 1, "real_permutations_equal": matched_positions,
                              "sha256_e_raw": digest, "same_sid_codes": True, "same_target_and_history": True,
                              "b0_original_metrics": preflight["metrics"],
                              "current_retrieval": root["test"][condition]["metrics"]}
    return {"result": "PASS", "test_shard_sha256_equal_count": len(sources),
            "condition_rows_exactly_paired": assertion_count, "conditions": changes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("independent_receipt", type=Path)
    parser.add_argument("input_extract", type=Path)
    parser.add_argument("e_evaluation", type=Path)
    parser.add_argument("b0_supplement", type=Path)
    args = parser.parse_args()
    result = main(load(args.independent_receipt), args.input_extract, args.e_evaluation, args.b0_supplement)
    print(json.dumps(result, sort_keys=True, indent=2))
