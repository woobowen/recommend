"""Verify and recompute all GRID recommendation metrics from projected rows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import struct

import numpy as np

from grid_projection import HEADER, MAGIC, RANK, TOP5, TOP10

DISCOUNTS = 1 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0.0, DISCOUNTS.cumsum()]
RANK_RECORD_BYTES = RANK.size + 40
PERMUTATIONS = {
    a | b << 2 | c << 4 | d << 6
    for a in range(4) for b in range(4) for c in range(4) for d in range(4)
    if len({a, b, c, d}) == 4
}

def get_member(root, meta):
    name = Path(meta["member"])
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("unsafe projection member")
    body = (root / name).read_bytes()
    if len(body) != meta["bytes"] or sha256(body).hexdigest() != meta["sha256"]:
        raise ValueError(f"projection member mismatch: {name}")
    return body

@lru_cache(maxsize=40)
def axis(root, meta_json):
    meta = json.loads(meta_json)
    rows = list(map(json.loads, get_member(root, meta).splitlines()))
    if len({row["user_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate projected user")
    return (np.array([row["target_item"] for row in rows]),
            tuple((row["user_id"], len(row["history_items"])) for row in rows))

@lru_cache(maxsize=60)
def check_shuffle(root, meta_json, axis_json, condition, dataset):
    _, history = axis(root, axis_json)
    body = get_member(root, json.loads(meta_json))
    if condition == "Normal":
        if body != bytes([255]) * len(history):
            raise ValueError("Normal projection contains shuffle permutations")
        return
    orders = {
        "S2": ("keep2_shuffle_suffix", [(0, 1) + p for p in permutations(range(2, 4))]),
        "S3a": ("shuffle_3", [p + (3,) for p in permutations(range(3))]),
        "S3b": ("keep1_shuffle_suffix", [(0,) + p for p in permutations(range(1, 4))]),
        "S4": ("shuffle_4", list(permutations(range(4)))),
    }
    label, choices = orders[condition]
    packed = [a | b << 2 | c << 4 | d << 6 for a, b, c, d in choices]
    position = 0
    for user, expected in history:
        groups = body[position]
        if groups != expected:
            raise ValueError("shuffle groups and projected history differ")
        observed_permutations = body[position + 1:position + 1 + groups]
        if len(observed_permutations) != groups or set(observed_permutations) - PERMUTATIONS:
            raise ValueError("invalid projected shuffle permutation")
        for index, observed in enumerate(observed_permutations):
            key = f"2026|{dataset}|{user}|{index}|{label}".encode()
            choice = int.from_bytes(sha256(key).digest(), "big") % len(packed)
            if observed != packed[choice]:
                raise ValueError(f"shuffle permutation disagrees with the production seed for {condition}")
        position += groups + 1
    if position != len(body):
        raise ValueError("extra projected shuffle records")

@lru_cache(maxsize=3)
def catalog(source):
    raw = source.read_bytes()
    identity = json.loads((source.parent / "identity.json").read_bytes())[source.stem]
    if sha256(raw).hexdigest() != identity["exported_catalog_sha256"]:
        raise ValueError("ordered GRID catalog differs from the frozen extraction")
    sid = list(map(bytes, json.loads(raw)))
    result = set(sid)
    if len(result) != len(sid):
        raise ValueError("non-injective GRID catalog")
    return result

def replay(request):
    root, asset_root, record = request
    projection = record["projection"]
    if projection["source_sha256"] != record["prediction_sha256_recomputed"]:
        raise ValueError("source hash differs between replay and audit")
    if projection["axis"]["sha256"] != record["ordered_axis_sha256_recomputed"]:
        raise ValueError("axis hash differs between replay and audit")
    meta_json = json.dumps(projection["axis"], sort_keys=True)
    targets, _ = axis(root, meta_json)
    check_shuffle(root, json.dumps(projection["shuffle"], sort_keys=True), meta_json,
                  record["condition"], record["dataset"].lower())
    sid_catalog = catalog(asset_root / f"{record['dataset'].lower()}.json")
    body = get_member(root, projection["candidates"])
    magic, rows, extras, exceptions, width = HEADER.unpack_from(body)
    if magic != MAGIC or rows != projection["rows"] or rows != len(targets) or width not in (2, 4):
        raise ValueError("wrong candidate projection header or row count")
    if len(sid_catalog) != projection["catalog_size"] or targets.min() < 0 or targets.max() >= len(sid_catalog):
        raise ValueError("wrong GRID item-axis conversion")
    end_extra = HEADER.size + extras * 4
    extra_sids = {body[i:i + 4] for i in range(HEADER.size, end_extra, 4)}
    if len(extra_sids) != extras or extra_sids & sid_catalog:
        raise ValueError("wrong out-of-catalog SID table")
    end_codes = end_extra + rows * 10 * width
    if len(body) != end_codes + exceptions * RANK_RECORD_BYTES:
        raise ValueError("wrong candidate projection length")
    codes = np.frombuffer(body, dtype=f"<u{width}", count=rows * 10, offset=end_extra).reshape(rows, 10)
    if codes.max() >= len(sid_catalog) + extras:
        raise ValueError("candidate index is outside decoded dictionaries")
    relevance = codes == targets[:, None]
    k5 = relevance[:, :5].copy()
    k10 = relevance.copy()
    tie_users = tie_boundary_users = 0
    last = -1
    for i in range(exceptions):
        begin = end_codes + i * RANK_RECORD_BYTES
        row, *indices = RANK.unpack_from(body, begin)
        if not last < row < rows:
            raise ValueError("duplicate or unordered rank exception")
        top5, top10 = indices[:5], indices[5:]
        if len(set(top5)) != 5 or not set(top5) <= set(TOP10) or sorted(top10) != TOP10:
            raise ValueError("wrong retained native rank positions")
        scores = struct.unpack_from("<10f", body, begin + RANK.size)
        expected = sorted(scores, reverse=True)
        if [scores[k] for k in top10] != expected or [scores[k] for k in top5] != expected[:5]:
            raise ValueError("rank exception does not agree with retained exact source scores")
        tie_users += int(len(set(scores)) < 10)
        tie_boundary_users += int(any(scores[k] == expected[4] for k in set(TOP10) - set(top5)))
        k5[row] = relevance[row, top5]
        k10[row] = relevance[row, top10]
        last = row
    scores = {}
    hits = relevance.sum(axis=1)
    for k, ranks in ((5, k5), (10, k10)):
        ideal_hits = np.minimum(hits, k)
        scores[f"recall@{k}"] = float(np.mean(ranks.sum(axis=1) / np.maximum(ideal_hits, 1)))
        ideal_dcg = IDEAL[ideal_hits]
        observed_dcg = (ranks * DISCOUNTS[:k]).sum(axis=1)
        scores[f"ndcg@{k}"] = float(np.divide(observed_dcg, ideal_dcg, out=np.zeros(rows), where=ideal_dcg > 0).mean())
    deltas = {name: value - record["computed_metrics"][name] for name, value in scores.items()}
    duplicates = np.diff(np.sort(codes, axis=1), axis=1) == 0
    counts = {
        "invalid_complete_sid_candidates": int((codes >= len(sid_catalog)).sum()),
        "duplicate_candidate_occurrences": int(duplicates.sum()),
        "users_with_duplicate_candidates": int(duplicates.any(axis=1).sum()),
        "users_with_multiple_target_slots": int((hits > 1).sum()),
        "users_with_score_ties": tie_users, "users_with_ties_crossing_top5": tie_boundary_users,
    }
    if max(map(abs, deltas.values())) > 1e-7 or any(
        count != record["anomalies"].get(key, 0) for key, count in counts.items()
    ):
        raise ValueError(f"projection replay disagrees with source audit: {record['source_path']}")
    return {"source_path": record["source_path"], "rows": rows, "computed_metrics": scores,
            "delta_from_raw_recompute": deltas, "anomalies": counts}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projection", type=Path)
    parser.add_argument("asset_catalogs", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    records = [r for r in json.loads(args.audit.read_bytes()) if r["family"] == "grid"]
    if not records or any(r.get("status") != "PASS" or "projection" not in r for r in records):
        raise ValueError("Expected a complete, successful source GRID source audit with projections")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        files = list(pool.map(replay, ((args.projection, args.asset_catalogs, r) for r in records), chunksize=8))
    summary = {
        "files": len(files), "rows": sum(file["rows"] for file in files),
        "maximum_absolute_difference": max(abs(v) for item in files for v in item["delta_from_raw_recompute"].values()),
    }
    args.output.write_text(json.dumps(summary | {"per_file": files}, indent=2) + "\n")
    print(json.dumps(summary))

if __name__ == "__main__":
    main()
