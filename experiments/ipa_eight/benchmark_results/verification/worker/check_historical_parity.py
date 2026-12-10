"""Compare benchmark anchors' two shared batches with the accepted IPA probe."""

import argparse
import json
from pathlib import Path


EXACT = ("groups", "candidates_per_group", "candidate_chunk", "gold_supervised_weight", "lr",
         "training_row_indices", "history_lengths", "trainable_tensors_with_grad",
         "frozen_tensors_with_grad", "exact", "valid", "duplicates", "zero_coefficient_groups")
NUMERIC = ("actor", "forward_kl", "gold_ntp", "total_loss", "max_abs_ratio_delta", "gradient_norm_preclip")


def records(path):
    if path.is_file():
        return [json.loads(line) for line in path.read_text().splitlines()]
    return []


def compare(previous, current):
    differences = {field: {"before": previous[field], "after": current[field]}
                   for field in EXACT if previous[field] != current[field]}
    numeric = {field: {"before": previous[field], "after": current[field],
                       "abs_delta": abs(previous[field] - current[field])}
               for field in NUMERIC}
    return {"step": current["step"], "phase": current["phase"], "exact_differences": differences,
            "numeric": numeric, "numerically_identical": all(d["abs_delta"] == 0 for d in numeric.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_raw", type=Path)
    parser.add_argument("benchmark_run", type=Path)
    args = parser.parse_args()
    plan = json.loads((args.benchmark_run / "plan.json").read_text())
    comparison = []
    for scene in plan["scenarios"]:
        if scene["lifecycle"] != "anchor":
            continue
        worker, = scene["workers"]
        old_job = "llama" if worker["unit"].startswith("llama") else "grid"
        historical = args.historical_raw / f"ipa-eight-{old_job}-20261209-r0" / "run" / worker["unit"] / worker["method"]
        current = args.benchmark_run / scene["id"] / worker["id"]
        old = records(historical / "updates.jsonl")[:2]
        new = records(current / "updates.jsonl")[:2]
        if old and new and (len(old) != 2 or old[0]["step"] != 1 or old[1]["step"] != 2):
            raise ValueError(f"Unexpected historical probe steps: {historical}")
        comparison.append({
            "anchor": scene["id"], "historical_path": str(historical), "benchmark_path": str(current),
            "old_updates_available": len(old), "new_updates_available": len(new),
            "compared": [compare(a, b) for a, b in zip(old, new)],
        })
    print(json.dumps(comparison, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
