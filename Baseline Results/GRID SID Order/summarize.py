"""Verify archived results and regenerate the four-run comparison."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNS = {
    "causal-beauty": HERE / "causal-beauty/formal",
    "causal-instruments": HERE / "causal-instruments/formal",
    "decoder-beauty": HERE.parent / "Beauty GRID Decoder Only/formal_v1",
    "decoder-instruments": HERE / "decoder-instruments/formal",
}
METRICS = ("recall@5", "recall@10", "ndcg@5", "ndcg@10")


def main():
    lines = [
        "# 四组正式全量测试", "",
        "括号内为相对同模型 unshuffle 的变化率，使用原始精度计算。", "",
        "| 运行 | 模式 | 用户数 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, folder in RUNS.items():
        stage = json.loads((folder / "run/stage_result.json").read_text(encoding="utf-8"))
        assert stage["completed"] and json.loads((folder / "status.json").read_text())["exit_code"] == 0
        assert stage["seed"] == 42 and stage["eval_seed"] == 2026
        assert set(stage["test_metrics"]) == {"unshuffle", "shuffle3", "shuffle4"}
        baseline = stage["test_metrics"]["unshuffle"]["metrics"]
        for mode in ("unshuffle", "shuffle3", "shuffle4"):
            row = json.loads((folder / "run" / f"test_{mode}.json").read_text())
            assert row == stage["test_metrics"][mode] and row["full_test"]
            assert row["users"] == (22363 if stage["dataset"] == "beauty" else 27530)
            assert row["checkpoint_sha256"] == stage["checkpoint_sha256"]
            cells = []
            for metric in METRICS:
                name = "test/" + metric
                value = row["metrics"][name]
                cell = f"{value:.6f}"
                if mode != "unshuffle":
                    cell += f" ({(value / baseline[name] - 1):+.2%})"
                cells.append(cell)
            lines.append("| " + " | ".join([key, mode, str(row["users"]), *cells]) + " |")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
