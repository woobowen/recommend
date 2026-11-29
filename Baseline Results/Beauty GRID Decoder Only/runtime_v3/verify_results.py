"""Validate the three saved formal results and compute relative changes."""

import argparse
import json
import math
from pathlib import Path

from run import sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    status = json.loads((args.job / "status.json").read_text())
    assert status["state"] == "completed" and status["exit_code"] == 0
    run = args.job / "run"
    result = json.loads((run / "stage_result.json").read_text())
    assert result["completed"] and not result["preflight"]
    assert result["seed"] == 42 and result["eval_seed"] == 2026
    model = json.loads((run / "model.json").read_text())
    assert model["decoder_layers"] == 8 and not model["encoder"]
    assert model["beam"] == 10 and model["attention"] == "causal"
    checkpoint = run / "checkpoints" / Path(result["checkpoint"]).name
    if checkpoint.exists():
        assert sha(checkpoint) == result["checkpoint_sha256"]

    modes = ("unshuffle", "shuffle3", "shuffle4")
    keys = ("recall@5", "recall@10", "ndcg@5", "ndcg@10")
    rows = {}
    assert set(result["test_metrics"]) == set(modes)
    for mode in modes:
        row = json.loads((run / f"test_{mode}.json").read_text())
        assert row == result["test_metrics"][mode]
        assert row["mode"] == mode and row["full_test"] and row["users"] == 22363
        assert row["checkpoint_sha256"] == result["checkpoint_sha256"]
        assert (row["shuffle_calls"] > 0) == (mode != "unshuffle")
        rows[mode] = {key: row["metrics"][f"test/{key}"] for key in keys}
        assert all(math.isfinite(value) and 0 <= value <= 1 for value in rows[mode].values())

    print("| 模式 | " + " | ".join(keys) + " |")
    print("|---|" + "---:|" * len(keys))
    for mode, metrics in rows.items():
        cells = []
        for key, value in metrics.items():
            base = rows["unshuffle"][key]
            cell = f"{value:.6f}"
            if mode != "unshuffle" and base:
                cell += f" ({100 * (value / base - 1):+.2f}%)"
            cells.append(cell)
        print(f"| {mode} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
