"""Render the primary Normal, within-model Shuffle and paired effect tables."""

import argparse
import csv
from pathlib import Path


ED = "LETTER-Beauty-LLaMA-ED"
MODELS = ("A", "A′", "B", ED)
CONDITIONS = ("normal", "shuffle2", "shuffle3a", "shuffle3b", "shuffle4")
DISPLAY = ("Normal", "Shuffle2", "Shuffle3a", "Shuffle3b", "Shuffle4")
METRICS = tuple(f"{family}@{k}" for family in ("ItemHit", "ItemNDCG") for k in (5, 10, 20))
LABELS = tuple(name.replace("ItemHit", "Recall").replace("ItemNDCG", "NDCG") for name in METRICS)


def table(headers, rows):
    output = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    output.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(output)


def model_label(model):
    return "ED" if model == ED else model


def rows_for(path, keys):
    with path.open(newline="", encoding="utf-8") as handle:
        records = {}
        for row in csv.DictReader(handle):
            key = tuple(row[field] for field in keys)
            if key in records:
                raise ValueError(f"Duplicate row {key}")
            records[key] = row
        return records


def render(metrics_path, effects_path):
    metrics = rows_for(metrics_path, ("model", "condition"))
    effects = rows_for(effects_path, ("comparison", "condition", "metric"))
    normal = [[model_label(model), *(f"{100 * float(metrics[model, 'normal'][m]):.4f}" for m in METRICS)]
              for model in MODELS]
    normal_delta = []
    within = []
    paired = []
    for model in MODELS[:-1]:
        row = [f"ED − {model}"]
        for metric in METRICS:
            effect = effects[f"{ED} − {model}", "normal", metric]
            row.append(f"{float(effect['percentage_point_change']):+.3f} pp / "
                       f"{float(effect['relative_change_percent']):+.2f}%")
        normal_delta.append(row)
    for model in MODELS:
        within.append([model_label(model), "Normal", *["0.00% / 100.00%"] * len(METRICS)])
        for condition, label in zip(CONDITIONS[1:], DISPLAY[1:], strict=True):
            row = [model_label(model), label]
            for metric in METRICS:
                effect = effects[f"{model}: Shuffle − Normal", condition, metric]
                row.append(f"{float(effect['relative_change_percent']):+.2f}% / "
                           f"{float(effect['retention_percent']):.2f}%")
            within.append(row)
    for condition, label in zip(CONDITIONS[1:], DISPLAY[1:], strict=True):
        for model in MODELS[:-1]:
            row = [label, model_label(model)]
            for metric in ("ItemHit@20", "ItemNDCG@20"):
                effect = effects[f"Difference in change: {ED} − {model}", condition, metric]
                row.append(
                    f"{float(effect['percentage_point_change']):+.3f} "
                    f"[{100 * float(effect['ci95_low']):+.3f}, {100 * float(effect['ci95_high']):+.3f}]"
                )
            paired.append(row)

    return "\n\n".join((
        "# Beauty A、A′、B、ED 主指标",
        "## 1. Normal",
        "六项均为 CCE 修正的 item-level 指标，绝对值单位为 %。",
        table(("模型", *LABELS), normal),
        "单元格给出 ED 减对照的百分点差（pp）与相对变化（%）。",
        table(("比较", *LABELS), normal_delta),
        "## 2. 各模型相对自身 Normal",
        "单元格依次给出相对变化与性能保持率。绝对指标请见正式主表。",
        table(("模型", "条件", *LABELS), within),
        "## 3. 配对差中差",
        "D = (ED Shuffle − ED Normal) − (对照 Shuffle − 对照 Normal)。"
        "下表列出 @20 效应及未作多重比较校正的 95% 区间，单位为 pp。",
        table(("条件", "对照", "Recall@20", "NDCG@20"), paired),
        "完整绝对值、16 项指标与全部配对效应见发表目录的 CSV。",
    )) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main_item_table", type=Path)
    parser.add_argument("effects", type=Path)
    args = parser.parse_args()
    print(render(args.main_item_table, args.effects), end="")


if __name__ == "__main__":
    main()
