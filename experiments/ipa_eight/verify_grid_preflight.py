"""Independently read the GRID CPU rows and recompute published Shuffle permutations."""

import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
from pathlib import Path


MODES = ("Normal", "S2", "S3a", "S3b", "S4")
IDENTITY = (0, 1, 2, 3)


def expected(dataset, uid, history_length, mode):
    if mode == "Normal":
        return None
    if mode in ("S2", "S3b"):
        fixed = 2 if mode == "S2" else 1
        choices = [tuple(range(fixed)) + tuple(p) for p in permutations(range(fixed, 4))]
        suffix = f"keep{fixed}_shuffle_suffix"
    else:
        n = 3 if mode == "S3a" else 4
        choices = [tuple(p) + tuple(range(n, 4)) for p in permutations(range(n))]
        suffix = f"shuffle_{n}"
    result = []
    for position in range(history_length):
        key = f"2026|{dataset}|{uid}|{position}|{suffix}"
        index = int.from_bytes(hashlib.sha256(key.encode()).digest(), "big") % len(choices)
        result.append(list(choices[index]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    common = {}
    inventory = {}
    for check in sorted((args.evidence / "grid-preflight").glob("**/check.json")):
        outcome = json.loads(check.read_text())
        unit = outcome["unit"]
        dataset = outcome["identity"]["dataset"].lower()
        catalog = json.loads((args.evidence / "catalogs" / f"{dataset}.json").read_text())
        if catalog["sid_sha256"] != outcome["identity"]["semantic_ids"]["sha256"]:
            raise ValueError(f"{unit} catalog SHA differs from its verified native tensor")
        sids = {tuple(item) for item in catalog["sids"]}
        records = []
        identity_moves = Counter()
        for mode in MODES:
            rows = [json.loads(line) for line in (check.parent / "evaluation" / f"{mode}.jsonl").read_text().splitlines()]
            if len(rows) != 3:
                raise ValueError(f"{unit}/{mode} does not have 3 validation rows")
            manifest = []
            for row in rows:
                uid, history, item, target = (row[name] for name in ("user_id", "history_items", "target_item", "target_sid"))
                if target != catalog["sids"][item]:
                    raise ValueError(f"{unit}/{mode} validation target does not bind to its catalog item")
                mask = [tuple(code) in sids for code in row["candidate_sid"]]
                if len(mask) != 10 or mask != row["catalog_valid"]:
                    raise ValueError(f"{unit}/{mode} candidate validity or native width differs")
                orders = expected(dataset, uid, len(history), mode)
                if row["shuffle_source_positions"] != orders:
                    raise ValueError(f"{unit}/{mode} published Shuffle positions differ for {uid}")
                if orders is not None:
                    identity_moves[mode] += sum(tuple(order) == IDENTITY for order in orders)
                manifest.append([uid, history, item, target])
            records.append(manifest)
        if any(record != records[0] for record in records[1:]):
            raise ValueError(f"{unit}: mode changed the validation history/target order")
        if dataset in common and common[dataset] != records[0]:
            raise ValueError(f"{unit}: B0 does not share the same validation axis")
        common[dataset] = records[0]
        inventory[unit] = {"check_source": str(check.relative_to(args.evidence)), "validation_users": len(records[0]),
                           "evaluation_rows_checked": len(MODES) * len(records[0]),
                           "post_lookup_identity_permutations": dict(identity_moves)}
    print(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    main()
