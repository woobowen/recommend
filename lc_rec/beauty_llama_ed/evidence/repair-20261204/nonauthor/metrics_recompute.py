"""Independent stdlib replay of every published/committed candidate and metric.

Never loads a model. All input files are read-only. Synthetic fixtures separately
cover hit/rank, collision, duplicate and off-catalog branches even for zero hits.
"""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random

MODES = ("normal", "shuffle2", "shuffle3a", "shuffle3b", "shuffle4")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def primary(sids, target, widths):
    hits = [i for i, sid in enumerate(sids, 1) if sid == target]
    rank = min(hits, default=0)
    start = sum(widths.get(sid, 1) for sid in sids[:rank-1]) if rank else 0
    width = widths[target]
    result = {f"hit@{k}": float(0 < rank <= k) for k in (1, 5, 10, 20)}
    for k in (5, 10, 20):
        result[f"ndcg@{k}"] = sum(1/math.log2(i+1) for i in hits if i <= k)
        result[f"mrr@{k}"] = 1/rank if 0 < rank <= k else 0.
        credit = min(width, max(0, k-start)) if rank else 0
        result[f"ItemHit@{k}"] = credit/width
        result[f"ItemNDCG@{k}"] = sum(1/math.log2(start+i+1) for i in range(1, credit+1))/width
    return result, rank


def module(path, expected, name):
    assert sha(path) == expected, (path, "identity")
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("generation", "metrics", "index", "official", "frozen", "output"):
        ap.add_argument("--"+name, type=Path, required=True)
    ap.add_argument("--failed-committed", action="store_true")
    args = ap.parse_args()
    official = module(args.official, "173c257a8711a885e8f6d5abcdb0ad2510ad4fab01c1700631b5ec261f50cd2d", "author")
    frozen = module(args.frozen, "bac195ad9df3459a22aa97a34b58c5e5f0b062dfccbe3d48f747fed9e995321d", "frozen")
    item_index = load(args.index)
    widths = Counter("".join(v) for v in item_index.values())
    token_names = sorted({token for sid in item_index.values() for token in sid})
    id_to_name = {i+32000:name for i,name in enumerate(token_names)}
    positions = [{name for sid in item_index.values() for name in [sid[i]]} for i in range(4)]
    with (args.metrics/"per_user.csv").open(newline="") as stream:
        actual = {(r["condition"], int(r["row_idx"])): r for r in csv.DictReader(stream)}
    rows = {mode: [] for mode in MODES}
    sources = {}
    for mode in MODES:
        if args.failed_committed:
            paths = sorted(args.generation.glob("chunks/*/"+mode+".jsonl"))
        else:
            paths = [args.generation/"final"/mode/"predictions.rank0.jsonl"]
        assert paths
        for path in paths:
            sources[str(path)] = sha(path)
            rows[mode].extend(json.loads(line) for line in path.read_text().splitlines())
    axes = [[r["row_idx"] for r in rows[mode]] for mode in MODES]
    assert all(axis == axes[0] for axis in axes)
    assert len(axes[0]) == len(set(axes[0]))
    assert set(actual) == {(mode, i) for mode in MODES for i in axes[0]}
    maximum = 0.
    coverage = Counter()
    for mode in MODES:
        for row in rows[mode]:
            assert row["target"] == "".join(item_index[str(row["target_item_id"])]), "target item/SID pairing"
            source = row["input_token_ids"]
            trace = row.get("beam")
            if trace:
                assert trace["actual_source_ids"] == [source]
                assert trace["actual_source_masks"] == [[1]*len(source)]
                assert trace["actual_source_positions"] == [list(range(len(source)))]
                assert trace["source_count"] == trace["encoder_calls"] == 1
            candidates = row["candidates"]
            assert len(candidates) == 20
            assert [c["sequence_score"] for c in candidates] == sorted([c["sequence_score"] for c in candidates], reverse=True)
            sids = []
            for ordinal, candidate in enumerate(candidates):
                assert candidate["generation_order"] == ordinal
                assert len(candidate["generated_token_ids"]) == 5 and candidate["generated_token_ids"][-1] == 2
                assert candidate["eos_position"] == 4 and math.isfinite(candidate["sequence_score"])
                assert candidate["sid"] == candidate["raw_decoded"].strip().replace(" ", "")
                names = [id_to_name[i] for i in candidate["generated_token_ids"][:4]]
                assert all(name in positions[i] for i,name in enumerate(names))
                assert candidate["sid"] == "".join(names), "token IDs/SID pairing"
                sids.append(candidate["sid"])
            assert row["sorted_generation_order"] == list(range(20))
            assert row["relevance"] == [int(sid == row["target"]) for sid in sids]
            expected, rank = primary(sids, row["target"], widths)
            control, control_rank = frozen.ranking(sids, row["target"])
            control.update(frozen.cce(sids, row["target"], widths))
            cce = official.compute_cce_metrics(sids, row["target"], widths, (5, 10, 20))
            assert rank == control_rank
            record = actual[mode, row["row_idx"]]
            assert int(record["first_target_rank"]) == rank
            maximum = max(maximum, *(abs(value-float(record[key])) for key, value in expected.items()),
                          *(abs(value-control[key]) for key, value in expected.items()),
                          *(abs(value-cce[key]) for key, value in expected.items() if key in cce))
            coverage["off_catalog_candidates"] += sum(sid not in widths for sid in sids)
            coverage["duplicate_candidates"] += len(sids)-len(set(sids))
            coverage["colliding_targets"] += widths[row["target"]] > 1
            coverage["hit_rows"] += rank > 0
    fixture = Counter()
    randomizer = random.Random(610321)
    for _ in range(2000):
        catalog = Counter({str(i): randomizer.randint(1, 5) for i in range(25)})
        sids = [str(randomizer.randrange(33)) for _ in range(20)]
        target = str(randomizer.randrange(25))
        expected, rank = primary(sids, target, catalog)
        control, control_rank = frozen.ranking(sids, target)
        control.update(frozen.cce(sids, target, catalog))
        cce = official.compute_cce_metrics(sids, target, catalog, (5, 10, 20))
        assert rank == control_rank
        maximum = max(maximum, *(abs(value-control[key]) for key, value in expected.items()),
                      *(abs(value-cce[key]) for key, value in expected.items() if key in cce))
        fixture["hit" if rank else "miss"] += 1
        fixture["duplicate"] += len(sids) > len(set(sids))
        fixture["off_catalog"] += any(sid not in catalog for sid in sids)
        fixture["collision_target"] += catalog[target] > 1
        for k in (1, 5, 10, 20):
            fixture[f"hit@{k}"] += 0 < rank <= k
    assert maximum <= 1e-13, maximum
    assert all(fixture[k] > 0 for k in ("hit", "miss", "duplicate", "off_catalog", "collision_target", "hit@1"))
    result = dict(status="PASS_COMMITTED_ONLY" if args.failed_committed else "PASS_PUBLISHED_ROWS",
        users=len(axes[0]), rows=sum(map(len, rows.values())), candidates=sum(map(len, rows.values()))*20,
        metrics_per_row=16, maximum_absolute_error=maximum, coverage=dict(coverage),
        synthetic_cases=2000, synthetic_coverage=dict(fixture), input_sha256=sources,
        metrics_sha256=sha(args.metrics/"per_user.csv"),
        note="Independent stdlib formulas, frozen Beauty evaluator and author CCE all compared. "
             "Raw generation completion/runner cleanup are separate checks.")
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
