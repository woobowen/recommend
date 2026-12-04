"""Recompute the released 28 test rows from original JSON."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("unshuffle", "shuffle3", "shuffle4", "keep1_shuffle_suffix", "keep2_shuffle_suffix")
METRICS = ("recall@5", "recall@10", "ndcg@5", "ndcg@10")
PRIOR = {
    "causal-beauty": "../causal-beauty/formal",
    "decoder-beauty": "../../Beauty GRID Decoder Only/formal_v1",
    "causal-instruments": "../causal-instruments/formal",
    "decoder-instruments": "../decoder-instruments/formal",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_rows(job):
    status = read(job / "status.json")
    stage = read(job / "run/stage_result.json")
    assert status["exit_code"] == 0 and stage["completed"]
    for mode, row in stage["test_metrics"].items():
        assert row == read(job / f"run/test_{mode}.json")
        assert row["full_test"] and row["checkpoint_sha256"] == stage["checkpoint_sha256"]
    return stage, stage["test_metrics"]


def main():
    print("# 发布指标\n\n括号为相对本次训练的 unshuffle 变化率。\n")
    print("| 运行 | 条件 | 用户数 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    count = 0
    groups = [(key, HERE / old, HERE / "prior_suffix" / key / "formal_v1", False)
              for key, old in PRIOR.items()]
    groups += [(p.name, p / "formal_v1", p / "keep1_formal_v1", True)
               for p in sorted((HERE / "followup").glob("*-seed*"))]
    for key, original, additional, publish_original in groups:
        stage, rows = run_rows(original)
        extension, suffix = run_rows(additional)
        assert stage["checkpoint_sha256"] == extension["checkpoint_sha256"]
        baseline = rows["unshuffle"]
        merged = {**(rows if publish_original else {}), **suffix}
        assert len(merged) == (5 if publish_original else 2)
        for mode in MODES:
            if mode not in merged:
                continue
            row = merged[mode]
            assert row["users"] == baseline["users"]
            values = []
            for metric in METRICS:
                name = "test/" + metric
                value = row["metrics"][name]
                entry = f"{value:.6f}"
                if mode != "unshuffle":
                    entry += f" ({value / baseline['metrics'][name] - 1:+.2%})"
                values.append(entry)
            print("| " + " | ".join([key, mode, str(row["users"]), *values]) + " |")
            count += 1
    assert count == 28


if __name__ == "__main__":
    main()
