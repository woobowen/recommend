"""Render a Chinese review table from the verified full comparison outputs."""
import argparse
import csv
import json
from pathlib import Path


KEYS = ("hit@5", "hit@10", "hit@20", "ndcg@5", "ndcg@10", "ndcg@20")
CONDITIONS = ("normal", "shuffle2", "shuffle3a", "shuffle3b", "shuffle4")
LABELS = dict(zip(CONDITIONS, ("Normal", "Shuffle2", "Shuffle3a", "Shuffle3b", "Shuffle4"), strict=True))


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def table(header, body):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(header)-1)) + " |",
            *["| " + " | ".join(row) + " |" for row in body]]


def annotate(effect):
    point = 100 * float(effect["absolute_change"])
    if not effect["ci95_low"]:
        return f"{point:+.4f}"
    return f"{point:+.4f} [{100*float(effect['ci95_low']):+.4f}, {100*float(effect['ci95_high']):+.4f}]"


def relative(effect, key="relative_change_percent", unit="%"):
    value = effect[key]
    return f"{float(value):+.2f}{unit}" if value else "无定义"


def interpret(effect, positive, negative):
    lo, hi = (float(effect[key]) for key in ("ci95_low", "ci95_high"))
    if lo > 0:
        return positive
    if hi < 0:
        return negative
    return "区间覆盖 0"


def render(root, out):
    summary = json.loads((root / "summary.json").read_text())
    if summary["status"] != "PASS_APRIME_COMPARISON" or summary["users"] != 22363 or summary["beams"] != 20:
        raise ValueError("expected accepted full comparison")
    metrics = {(row["model"], row["condition"]): row for row in rows(root / "metrics.csv")}
    effects = {(row["comparison"], row["condition"], row["metric"]): row for row in rows(root / "effects.csv")}
    parts = ["# LETTER Beauty 历史 SID 注意力对照", "",
             "A 为历史训练实现，A′ 与 B 使用各自从相同预训练基座独立训练的 seed 42 模型。A′ 使用全因果注意力，B 只额外开放历史 SID 之间的双向边。", "",
             "## 三组正式指标", ""]
    parts += table(["模型 / 条件", *KEYS], [
        [f"{model} / {LABELS[condition]}", *[f"{float(metrics[model, condition][key]):.8f}" for key in KEYS]]
        for model in ("A", "A′", "B") for condition in CONDITIONS])
    parts += ["", "全部 16 项与精度未舍入的数值见 [metrics.csv](metrics.csv)。", "", "## Normal 差异", "",
              "每格给出百分点差值和相对于被比较的基准组的百分变化。B 与 A′ 另有用户配对 95% 区间。", ""]
    normal = []
    for comparison in ("A′ − A", "B − A′", "B − A"):
        normal.append([comparison, *[
            f"{annotate(effects[comparison, 'normal', key])} / {relative(effects[comparison, 'normal', key])}"
            for key in KEYS]])
    parts += table(["比较", *KEYS], normal)
    parts += ["", "## Shuffle 与自身 Normal 的相对变化", ""]
    parts += table(["模型 / 条件", *KEYS], [
        [f"{model} / {LABELS[condition]}", *[
            relative(effects[model + ": Shuffle − Normal", condition, key])
            for key in KEYS]]
        for model in ("A", "A′", "B") for condition in CONDITIONS[1:]])
    parts += ["", "## 控制组配对差异", "",
              "绝对能力差为 B − A′。损失差 D 为两组各自 Shuffle − Normal 的差，D 为正时表示 B 的绝对损失较小。表内单位为百分点，方括号为 95% 区间。", ""]
    interaction = "D: (B Shuffle − B Normal) − (A′ Shuffle − A′ Normal)"
    parts += table(["条件 / 对比", *KEYS], [
        [f"{LABELS[condition]} / {name}", *[annotate(effects[comparison, condition, key]) for key in KEYS]]
        for condition in CONDITIONS[1:] for name, comparison in (("B − A′", "B − A′"), ("D", interaction))])
    parts += ["", "## 结果解读", ""]
    for key in ("hit@10", "ndcg@10"):
        normal_row = effects["B − A′", "normal", key]
        parts.append(f"- {key} 的 Normal 差异为 {annotate(normal_row)} 个百分点。"
                     f"{interpret(normal_row, 'B 的 Normal 水平较高。', 'B 的 Normal 损失仍存在。')}。".replace("。。", "。"))
        for condition in CONDITIONS[1:]:
            absolute = effects["B − A′", condition, key]
            signal = effects[interaction, condition, key]
            gap = relative(signal, "relative_normal_change_gap_pp", " 个百分点")
            explanation = interpret(absolute, "B 的 Shuffle 绝对指标也较高", "B 的 Shuffle 绝对指标较低")
            moderation = interpret(signal, "B 的绝对损失较小", "B 的绝对损失较大")
            parts.append(f"- {LABELS[condition]} 的 {key} 绝对差为 {annotate(absolute)}，D 为 {annotate(signal)}。"
                         f"相对变化之差为 {gap}。绝对指标显示{explanation}，D 显示{moderation}。")
    parts += ["", "相对降幅使用模型自身 Normal 作分母。应结合表中的 Shuffle 绝对指标、Normal 差异和 D 解读降幅。",
              "两组共用 5,000 次用户抽样索引，PCG64 seed 20261113，区间为 2.5% 与 97.5% 分位数，未做多重比较调整。",
              "区间反映固定模型上的用户抽样波动。训练种子、数据域和模型骨干的跨设置稳定性仍需其他实验验证。",
              "A 与 A′ 的差异反映新旧训练执行条件的综合差异。B 的正式历史记录未保存完整 step-zero 张量哈希。",
              "", "全部差异、绝对及相对变化和配对定义见 [effects.csv](effects.csv) 与 [summary.json](summary.json)。", ""]
    with out.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(parts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.comparison, args.output)
