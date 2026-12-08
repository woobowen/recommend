"""Fixed CPU preflight for the exact Beauty B0, native loss and five-condition chain."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from grid_route import CONDITIONS, Route, native_windows


def verify_native_window_selection():
    source = [(19, tuple(range(33))), (4, (55, 58, 59)), (30, (60,))]
    enumerated = [(uid, sequence[max(start, end - 30):end - 1], sequence[end - 1])
                  for uid, sequence in source
                  for end in range(2, len(sequence) + 1)
                  for start in range(end - 1)]
    generator = torch.Generator().manual_seed(42)
    selected = sorted(set(torch.randint(len(enumerated), (128,), generator=generator).tolist()))
    generator = torch.Generator().manual_seed(42)
    observed = [(row.uid, row.history, row.item) for row in native_windows(source, generator)]
    if observed != [enumerated[index] for index in selected]:
        raise AssertionError("Optimized window membership or trim differs from native loop")


def verify_paths(route, row):
    target = torch.tensor(route.target(row))
    alternate = replace(row, item=(row.item + 1) % len(route.catalog))
    with route.policy(), torch.no_grad():
        candidate_logits = route.action_logits(row, target[None])
        for observed, unaffected in zip(candidate_logits, route.action_logits(alternate, target[None])):
            torch.testing.assert_close(observed, unaffected, atol=0, rtol=0)
        with route.reference():
            for live, reference in zip(candidate_logits, route.action_logits(row, target[None])):
                torch.testing.assert_close(live, reference, atol=0, rtol=0)
        _, labels = route._gold_batch([row])
        torch.testing.assert_close(target, labels.labels["sequence_data"], atol=0, rtol=0)
        original_gold = route.gold(row)
        candidate_gold = sum(torch.nn.functional.cross_entropy(logits, target[j:j + 1])
                             for j, logits in enumerate(candidate_logits))
        torch.testing.assert_close(original_gold, candidate_gold, atol=3e-5, rtol=3e-6)
        groups, old = route.sample(row, 10, torch.Generator().manual_seed(412))
        replay = route.action_logits(row, groups)
        for j, logit in enumerate(replay):
            lp = logit.log_softmax(dim=-1).gather(1, groups[:, j:j + 1]).squeeze(1)
            torch.testing.assert_close(lp, old[:, j], atol=3e-5, rtol=3e-6)
        return {"history_length": len(row.history), "old_shape": list(old.shape),
                "target_sid": target.tolist(), "gold_native": float(original_gold),
                "gold_recomputed": float(candidate_gold), "row": route.row_key(row)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    assets = json.loads(Path(__file__).with_name("grid_assets.json").read_text())
    verify_native_window_selection()
    route = Route({"assets": assets, "seed": 42, "shuffle_seed": 2026, "device": "cpu"})
    rows = route.train_rows()
    report = {
        "scope": "read-only CPU; no update, no GPU, no testing split",
        "identity": route.identity,
        "optimized_window_membership_matches_native": True,
        "samples": [verify_paths(route, min(rows, key=route.history_length)),
                    verify_paths(route, max(rows, key=route.history_length))],
        "five_conditions": route.evaluate("validation", tuple(CONDITIONS), 8, args.output / "eval"),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"samples": report["samples"], "five_conditions": report["five_conditions"],
                      "train_population": route.identity["train_population"]}, indent=2))


if __name__ == "__main__":
    main()
