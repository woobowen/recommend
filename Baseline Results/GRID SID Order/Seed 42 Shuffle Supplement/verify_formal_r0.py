"""Verify downloaded runner output and compare full coverage across conditions."""
import argparse
import gzip
import json
from pathlib import Path

from recompute_grid import verify


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def coordinates(folder, expected):
    rows = {}
    source_rows = set()
    with gzip.open(folder / "candidates.jsonl.gz", "rt", encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            user = row["user_id"]
            source_row = row["source_row"]
            if user in rows or source_row in source_rows or not 0 <= source_row < expected:
                raise ValueError(f"Repeated or invalid identity in {folder}: {user}")
            if len(row["candidate_sid"]) != 10:
                raise ValueError(f"Wrong candidate count in {folder}: {user}")
            source_rows.add(source_row)
            rows[user] = (source_row, row["source_shard"], row["source_shard_row"],
                          row["target_item"], row["target_sid"], row["history_sid"],
                          row["history_mask"])
    if len(rows) != expected:
        raise ValueError(f"Incomplete test axis in {folder}")
    return rows


def verify_model(root, model):
    job = root / model
    if (job / "exit.txt").read_text().strip() != "0":
        raise ValueError(f"Nonzero runner exit: {model}")
    expected = read(Path(__file__).with_name("bindings") / f"{model}.json")
    full_users = expected["expected_users"]
    results = {}
    previous = None
    for condition in ("S2", "S3b"):
        folder = job / condition
        runtime = read(folder / "preflight.json")
        binding = read(folder / "binding.json")
        if (binding != expected or runtime["model"] != model or runtime["condition"] != condition
                or runtime["users"] != full_users or not runtime["full_test"]
                or runtime["checkpoint_sha256"] != expected["files"][expected["checkpoint"]]):
            raise ValueError(f"Formal identity mismatch: {folder}")
        replay = verify(folder)
        if replay != read(job / f"{condition}.verify.json"):
            raise ValueError(f"Local and server replay disagree: {folder}")
        current = coordinates(folder, full_users)
        if previous is not None and current != previous:
            raise ValueError(f"Input coordinates differ between conditions: {model}")
        previous = current
        results[condition] = {**runtime, "replay": replay,
                              "candidate_bytes": (folder / "candidates.jsonl.gz").stat().st_size}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = {f"G{i}": verify_model(args.root, f"G{i}") for i in range(1, 5)}
    print(json.dumps(result, indent=2))
