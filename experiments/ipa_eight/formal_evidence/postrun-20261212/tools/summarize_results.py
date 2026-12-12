"""Build a reviewable best-checkpoint overview from the full recomputed metric table."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")
METHODS = ("PU", "QU", "Beam-QU", "Beam-PU", "PF", "QF", "PLU", "QLU")
FRAMEWORKS = {"ed": "普通 ED", "causal-ed": "Token-causal ED", "decoder": "Causal DO",
              "llama": "LETTER A0 LLaMA"}


def score(row):
    value = f'{float(row["absolute_score"]) * 100:.3f}'
    delta = f'{float(row["delta_vs_b0"]) * 100:+.3f}' if row["delta_vs_b0"] else "缺"
    return f"{value}（{delta}）"


def build(metric_file, matrix_file, target):
    cells = defaultdict(dict)
    with metric_file.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            chosen_metric = "recall@5" if row["family"] == "grid" else "hit@5"
            if row["selection"] == "best" and row["metric"] == chosen_metric:
                key = row["dataset"], row["framework"], row["method"]
                cells[key][row["condition"]] = row
    matrix = json.loads(matrix_file.read_text(encoding="utf-8"))
    method_groups = defaultdict(dict)
    for job in matrix["jobs"]:
        method_groups[job["dataset"], job["framework"]][job["method"]] = job["id"]
    output = [
        "# 已完成 IPA 的最佳验证 checkpoint 测试结果",
        "",
        "每格显示绝对成绩（%，三位小数）及相对匹配 B0 的变化（百分点）。"
        "GRID 指标是原生 Recall@5，LETTER 指标是 SID Hit@5。",
        "末列是 IPA 自身从 Normal 到 S4 的相对降幅。缺表示对应的正式 B0 成绩未取得。"
        "未完成格的既有部分预测未进入结果表。",
        "",
        "[CSV](final-results.csv) 与 [JSON](final-results.json) 保留五条件全部指标的原精度、"
        "已复算值、各类别 B0、相对 B0 变化及 Shuffle 降幅。"
        "GRID 的 last checkpoint 也保留在完整表，权重相同的 best/last 标记共用一次物理评价。",
    ]
    for dataset in ("Beauty", "Toys", "Instruments"):
        for framework, display in FRAMEWORKS.items():
            methods = method_groups.get((dataset, framework))
            if not methods:
                continue
            output.extend([
                "", f"## {dataset} · {display}", "",
                "| IPA | Best 步 | Normal | S2 | S3a | S3b | S4 | S4 相对降幅 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for method in METHODS:
                if method not in methods or (framework == "llama" and method not in ("PU", "QU")):
                    continue
                result = cells.get((dataset, framework, method))
                if result:
                    if set(result) != set(CONDITIONS):
                        raise ValueError(f"Incomplete published result for {methods[method]}")
                    values = [method, result["Normal"]["step"]] + [score(result[c]) for c in CONDITIONS]
                    values.append(f'{100 * float(result["S4"]["relative_shuffle_drop"]):.3f}%')
                else:
                    values = [method, "未完成", "—", "—", "—", "—", "—", "—"]
                output.append("| " + " | ".join(values) + " |")
    target.write_text("\n".join(output) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.metrics, args.matrix, args.output)


if __name__ == "__main__":
    main()
