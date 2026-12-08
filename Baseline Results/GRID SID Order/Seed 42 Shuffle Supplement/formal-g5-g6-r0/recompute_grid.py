"""Audit saved GRID candidates and recompute the frozen native retrieval metrics."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from grid_suffix import order_for


def verify(folder, peer=None):
    result = json.loads((folder / "preflight.json").read_text())
    binding = json.loads((folder / "binding.json").read_text())
    mode = result["condition"]
    datasets = {"G1": "beauty", "G2": "beauty", "G3": "instruments", "G4": "instruments",
                "G5": "instruments"}
    dataset = datasets[result["model"]]
    digest = hashlib.sha256()
    sums = {}
    seen = set()
    rows = 0
    with gzip.open(folder / "candidates.jsonl.gz", "rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            user = row["user_id"]
            if row["row"] != rows or user in seen:
                raise ValueError(f"Invalid test row {rows}")
            seen.add(user)
            rows += 1
            candidates = row["candidate_sid"]
            scores = bytes.fromhex(row["scores_hex"])
            if row["score_dtype"] != "torch.float32" or len(scores) != 4 * len(candidates):
                raise ValueError(f"Invalid native score payload at row {rows}")
            history = row["history_sid"]
            masks = row["history_mask"]
            if len(history) != len(masks):
                raise ValueError(f"Missing history coordinate at row {rows}")
            if mode in ("S2", "S3b"):
                expected = [order_for(result["eval_seed"], dataset, user, i, mode)
                            if any(valid) else (0, 1, 2, 3) for i, valid in enumerate(masks)]
                if row["permutation"] != [list(order) for order in expected]:
                    raise ValueError(f"Incorrect history permutation at row {rows}")
            matches = [item == row["target_sid"] for item in candidates]
            for k in (5, 10):
                size = min(k, len(candidates))
                order = row["topk_indices"][str(k)]
                if len(order) != size or len(set(order)) != size or any(
                    i < 0 or i >= len(candidates) for i in order
                ):
                    raise ValueError(f"Invalid top-k at row {rows}")
                relevant = sum(matches)
                weights = [1 / math.log2(i + 2) for i in range(size)]
                dcg = sum(weights[rank] for rank, candidate in enumerate(order) if matches[candidate])
                ideal = sum(weights[:min(relevant, size)])
                for name, value in (("recall", sum(matches[i] for i in order) / max(1, min(k, relevant))),
                                    ("ndcg", dcg / ideal if ideal else 0)):
                    key = f"test/{name}@{k}"
                    sums[key] = sums.get(key, 0.0) + value
    if rows != result["users"] or (result["full_test"] and rows != binding["expected_users"]):
        raise ValueError("Unexpected evaluation size")
    if digest.hexdigest() != result["candidate_identity_sha256"]:
        raise ValueError("Candidate file does not match the observation digest")
    metrics = {key: value / rows for key, value in sums.items()}
    for key, value in metrics.items():
        # Python replay uses double accumulators, while native per-user reductions use float32.
        if not math.isclose(value, result["metrics"][key], abs_tol=1e-7):
            raise ValueError(f"Native output replay failed for {key}: {value}")
    if peer is not None:
        other = json.loads((peer / "preflight.json").read_text())
        keys = ("candidate_identity_sha256", "metrics", "model", "condition", "checkpoint_sha256", "users", "batches")
        if any(result[key] != other[key] for key in keys):
            raise ValueError("Output-enabled and output-disabled observations differ")
    return dict(users=rows, retrieval_metrics=metrics, raw_candidate_sha256=digest.hexdigest(),
                matched_without_file_output=peer is not None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--without-output", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, args.without_output), indent=2))
