"""Recompute every formal paired comparison from aligned user metric matrices."""

import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np

from project_historical import AXIS_HASH, CONDITIONS, INDEX_HASH, USERS, compact

ED = "LETTER-Beauty-LLaMA-ED"
MODELS = ("A", ED, "A′", "B")
METRICS = tuple([f"hit@{k}" for k in (1, 5, 10, 20)] +
                [f"{key}@{k}" for key in ("ndcg", "mrr", "ItemHit", "ItemNDCG") for k in (5, 10, 20)])
PRIMARY = tuple(name for name in METRICS if name.startswith("Item"))
SEED = 20261113
REPLICATES = 5000
TOL = 1e-13
ED_AXIS = ("user_id", "target_item_id", "target_sid")
REPS_HASH = "2c3905c7666c8639a02c2836cf34217c6d49d0753de1a25f81cec5c1bd2b031d"


def files_digest(path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return {"sha256": digest.hexdigest(), "bytes": stream.tell()}


def check_identity(path, expected):
    actual = files_digest(path)
    assert all(actual[k] == expected[k] for k in actual), (path, actual, expected)
    return actual


def check_delta(name, candidate, expected, discrepancies):
    left = np.asarray(candidate)
    right = np.asarray(expected)
    assert left.shape == right.shape, (name, left.shape, right.shape)
    delta = float(np.max(np.abs(left - right)))
    assert delta <= TOL, (name, delta)
    discrepancies[name] = delta


def reorder_axis(labels):
    labels = labels.tolist()
    assert len(labels) == len(METRICS) and set(labels) == set(METRICS)
    return [labels.index(k) for k in METRICS]


def load_user_tables(root, ed_original, ed_independent):
    formal = root / "official"
    historical = root / "historical"
    receipt = json.loads((formal / "completion.json").read_bytes())["files"]
    for name, expected in receipt.items():
        check_identity(formal / name, expected)
    joined = json.loads((formal / "summary.json").read_bytes())["data"]
    check_identity(ed_original.parent / "completion.json", joined["ED_metric_completion"])
    ed_receipt = json.loads((ed_original.parent / "completion.json").read_bytes())["files"]
    check_identity(ed_original, ed_receipt["arrays.npz"])
    row_idx = np.arange(USERS)
    with np.load(ed_original, allow_pickle=False) as stored:
        assert tuple(stored["condition"]) == CONDITIONS and np.array_equal(stored["row_idx"], row_idx)
        axes = {axis: stored[axis] for axis in ED_AXIS}
        ed = stored["per_user_values"][:, :, reorder_axis(stored["metric"])]
    assert sha256(compact(axes["user_id"].tolist())).hexdigest() == AXIS_HASH
    assert len(set(axes["user_id"])) == USERS
    deltas = {}
    if ed_independent is not None:
        with np.load(ed_independent, allow_pickle=False) as stored:
            assert tuple(stored["condition"]) == CONDITIONS and np.array_equal(stored["row_idx"], row_idx)
            assert all(np.array_equal(stored[k], axes[k]) for k in ED_AXIS)
            rebuilt = stored["per_user_values"][:, :, reorder_axis(stored["metric"])]
        check_delta("ED independent candidate matrix versus original", rebuilt, ed, deltas)
        ed = rebuilt

    old_claim = joined["A_prime_B_arrays"]
    check_identity(historical / "arrays.npz", old_claim)
    old_receipt = json.loads((historical / "completion.json").read_bytes())["files"]
    check_identity(historical / "arrays.npz", old_receipt["arrays.npz"])
    check_identity(historical / "summary.json", old_receipt["summary.json"])
    with np.load(historical / "arrays.npz", allow_pickle=False) as stored:
        assert tuple(stored["model"]) == ("A′", "B")
        assert tuple(stored["condition"]) == CONDITIONS and np.array_equal(stored["row_idx"], row_idx)
        assert str(stored["user_axis_sha256"]) == AXIS_HASH
        assert all(np.array_equal(stored[k], axes[k]) for k in ED_AXIS)
        metric_order = reorder_axis(stored["metric"])
        aprime, b = stored["per_user_values"][:, :, :, metric_order]
        fixed_draws = stored["bootstrap_means"][:, :, :, metric_order]
    a = []
    for condition, claim in zip(CONDITIONS, joined["A_arrays"], strict=True):
        path = historical / f"cpu-eval-{condition}-r0/primary/per_user_metrics.npz"
        check_identity(path, claim)
        with np.load(path, allow_pickle=False) as stored:
            assert str(stored["user_axis_sha256"]) == AXIS_HASH and np.array_equal(stored["row_idx"], row_idx)
            a.append(stored["values"][:, reorder_axis(stored["keys"])])
    check_identity(historical / "A-published-metrics.csv", joined["A_table"])
    prior_a = read_metric_csv(historical / "A-published-metrics.csv", ("condition",))
    a = np.stack(a)
    for i, condition in enumerate(CONDITIONS):
        check_delta(f"A published aggregation {condition}", a[i].mean(axis=0), prior_a[(condition,)], deltas)
    matrices = np.stack((a, ed, aprime, b))
    assert matrices.shape == (4, 5, USERS, 16) and np.isfinite(matrices).all()
    return matrices, axes, fixed_draws, deltas


def read_metric_csv(path, keynames):
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    matrix = {tuple(row[key] for key in keynames): [float(row[name]) for name in METRICS] for row in rows}
    assert len(matrix) == len(rows)
    return matrix


def code_sid(tokens):
    tokens = np.asarray(tokens, dtype=np.int64)
    return np.bitwise_or.reduce((tokens - 32000) << np.array([0, 10, 20, 30]), axis=-1)


def projected_metrics(root, index_path, replay_path, axes, matrices, deltas):
    raw = index_path.read_bytes()
    assert sha256(raw).hexdigest() == INDEX_HASH
    index = json.loads(raw)
    token_map = {symbol: i for i, symbol in enumerate(sorted({s for item in index.values() for s in item}), 32000)}
    encoded = code_sid([[token_map[s] for s in item] for item in index.values()])
    code_values, counts = np.unique(encoded, return_counts=True)
    items = dict(zip(index, encoded, strict=True))
    target_code = np.fromiter((items[item] for item in axes["target_item_id"]), dtype=np.int64)
    target_width = counts[np.searchsorted(code_values, target_code)]
    assert ["".join(index[item]) for item in axes["target_item_id"]] == axes["target_sid"].tolist()
    ranks = np.arange(1, 21)
    discounts = 1 / np.log2(ranks + 1)
    diagnostics = {}
    input_fingerprints = {}
    for i, name in ((0, "A"), (2, "Aprime"), (3, "B")):
        with np.load(root / "historical/candidates" / f"{name}.npz", allow_pickle=False) as stored:
            assert str(stored["model"]) == MODELS[i] and tuple(stored["condition"]) == CONDITIONS
            assert np.array_equal(stored["row_idx"], np.arange(USERS))
            assert all(np.array_equal(stored[k], axes[k]) for k in ED_AXIS)
            scores = stored["sequence_score"]
            tokens = stored["generated_token_ids"]
            order = stored["sorted_generation_order"]
            assert scores.shape == (5, USERS, 20) and scores.dtype == np.float64
            assert tokens.shape == (5, USERS, 20, 5) and (tokens[:, :, :, 4] == 2).all()
            assert np.array_equal(order, np.argsort(-scores, axis=-1, kind="stable"))
            input_fingerprints[name] = stored["input_nonpadding_tokens_sha256"]
            candidate_code = np.take_along_axis(code_sid(tokens[:, :, :, :4]), order, axis=2)
            source = json.loads(str(stored["source_receipts"]))
            if name == "A":
                claims = json.loads((root / "historical/A-formal-run.json").read_bytes())["modes"]
                for condition in CONDITIONS[1:]:
                    assert source[condition][0]["sha256"] == claims[condition]["prediction_sha256"]
            else:
                claims = json.loads((root / "historical/summary.json").read_bytes())["runs"][MODELS[i]]["conditions"]
                for condition in CONDITIONS:
                    assert all(source[condition][0][k] == claims[condition]["raw_predictions"][k]
                               for k in ("path", "sha256", "bytes"))
            assert all(sum(row["rows"] for row in source[condition]) == USERS for condition in CONDITIONS)
        pos = np.searchsorted(code_values, candidate_code)
        clipped = np.minimum(pos, len(code_values) - 1)
        inside = code_values[clipped] == candidate_code
        widths = np.where(inside, counts[clipped], 1)
        hits = candidate_code == target_code[None, :, None]
        first = np.min(np.where(hits, ranks, 21), axis=-1)
        slot_start = np.take_along_axis(np.cumsum(widths, axis=-1) - widths + 1,
                                        np.minimum(first, 20)[..., None] - 1, axis=-1)
        slot_ranks = slot_start + np.arange(int(target_width.max()))
        valid = (first <= 20)[..., None] & (np.arange(int(target_width.max())) < target_width[:, None])
        dcg = np.where(valid, 1 / np.log2(slot_ranks + 1), 0.0)
        values = np.stack(
            [first <= k for k in (1, 5, 10, 20)] +
            [(hits[..., :k] * discounts[:k]).sum(axis=-1) for k in (5, 10, 20)] +
            [np.where(first <= k, 1 / first, 0.0) for k in (5, 10, 20)] +
            [(valid & (slot_ranks <= k)).sum(axis=-1) / target_width for k in (5, 10, 20)] +
            [(dcg * (slot_ranks <= k)).sum(axis=-1) / target_width for k in (5, 10, 20)],
            axis=-1)
        check_delta(f"{name} candidate projection versus original user metrics", values, matrices[i], deltas)
        diagnostics[name] = {
            condition: {"user_records": USERS, "candidates": USERS * 20,
                        "outside_catalog": int((~inside[k]).sum()),
                        "collision_candidates": int((widths[k] > 1).sum()),
                        "duplicate_candidates": int((np.diff(np.sort(candidate_code[k], axis=-1), axis=-1) == 0).sum())}
            for k, condition in enumerate(CONDITIONS)}
    mismatches = {
        key: dict(zip(CONDITIONS, np.any(input_fingerprints[left] != input_fingerprints[right], axis=-1).sum(axis=-1).tolist(), strict=True))
        for key, left, right in (("A_vs_Aprime", "A", "Aprime"), ("A_vs_B", "A", "B"), ("Aprime_vs_B", "Aprime", "B"))}
    assert not any(mismatches["Aprime_vs_B"].values())
    if replay_path is not None:
        seen = np.zeros(USERS, dtype=np.bool_)
        frozen = np.empty((5, USERS, 32), dtype=np.uint8)
        with gzip.open(replay_path, "rb") as stream:
            for line in stream:
                row = json.loads(line)
                i = row["row_idx"]
                assert 0 <= i < USERS and not seen[i]
                assert (row["user_id"], row["target"]) == (axes["user_id"][i], axes["target_sid"][i])
                seen[i] = True
                hashes = [row["original_sha256"]] + [row["conditions"][c]["input_sha256"] for c in CONDITIONS[1:]]
                for j, identity in enumerate(hashes):
                    frozen[j, i] = np.frombuffer(bytes.fromhex(identity), dtype=np.uint8)
        assert seen.all()
        for name, digests in input_fingerprints.items():
            key = f"{name}_vs_ED_verified_frozen_replay"
            mismatches[key] = dict(zip(CONDITIONS, np.any(digests != frozen, axis=-1).sum(axis=-1).tolist(), strict=True))
            assert not any(mismatches[key].values()), (key, mismatches[key])
    return diagnostics, mismatches


def resample(matrices):
    rng = np.random.Generator(np.random.PCG64(SEED))
    digest = sha256()
    # Build separate per-model matrices. Accumulate multiplicities with add.at
    # and apply each draw to the matching rows of every model and condition.
    by_model = [np.moveaxis(cube, 1, 0).reshape(USERS, 5 * 16) for cube in matrices]
    sampled = np.empty((REPLICATES, 4, 5, 16), dtype=np.float64)
    for start in range(0, REPLICATES, 40):
        stop = min(start + 40, REPLICATES)
        sample = rng.integers(USERS, size=(stop - start, USERS), dtype=np.int64)
        digest.update(sample.astype("<i8", copy=False).tobytes())
        counts = np.zeros(sample.shape, dtype=np.float64)
        np.add.at(counts, (np.arange(stop - start)[:, None], sample), 1.0)
        for j, table in enumerate(by_model):
            sampled[start:stop, j] = (counts @ table).reshape(stop - start, 5, 16) / USERS
    return sampled, digest.hexdigest()


def all_contrasts():
    """Yield axis coordinates of each side of each signed contrast."""
    for j, condition in enumerate(CONDITIONS):
        for i in (0, 2, 3):
            yield f"{ED} − {MODELS[i]}", condition, ((i, j),), ((1, j),)
            if j:
                yield f"Difference in change: {ED} − {MODELS[i]}", condition, ((i, j), (i, 0)), ((1, j), (1, 0))
        if j:
            for i, label in enumerate(MODELS):
                yield f"{label}: Shuffle − Normal", condition, ((i, 0),), ((i, j),)
    for i, label in enumerate(MODELS):
        for left, right in ((1, 4), (2, 3), (2, 4), (3, 4)):
            yield f"{label}: {CONDITIONS[right]} − {CONDITIONS[left]}", CONDITIONS[right], ((i, left),), ((i, right),)


def estimate(t, coords):
    value = t[..., coords[0][0], coords[0][1], :]
    if len(coords) == 2:
        value = value - t[..., coords[1][0], coords[1][1], :]
    return value


def effect_table(points, draws):
    result = {}
    for contrast, condition, left, right in all_contrasts():
        l = estimate(points, left)
        r = estimate(points, right)
        empirical = np.sort(estimate(draws, right) - estimate(draws, left), axis=0)
        q = np.array([.025, .975]) * (len(draws) - 1)
        low = np.floor(q).astype(int)
        high = np.ceil(q).astype(int)
        ci = empirical[low, :] + (empirical[high, :] - empirical[low, :]) * (q - low)[:, None]
        for j, metric in enumerate(METRICS):
            ratio = r[j] / l[j] if l[j] and len(left) == 1 else None
            result[contrast, condition, metric] = {
                "left": l[j], "right": r[j],
                "absolute_change": r[j] - l[j], "percentage_point_change": 100 * (r[j] - l[j]),
                "relative_change_percent": None if ratio is None else 100 * (ratio - 1),
                "retention_percent": None if ratio is None else 100 * ratio,
                "ci95_low": ci[0, j], "ci95_high": ci[1, j]}
    return result


def check_effects(path, effects, deltas):
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    official = {(row["comparison"], row["condition"], row["metric"]): row for row in rows}
    assert len(official) == len(rows) == len(effects) == 944 and set(official) == set(effects)
    by_field = defaultdict(list)
    for identity, candidate in effects.items():
        expected = official[identity]
        for field, value in candidate.items():
            assert (value is None) == (expected[field] == ""), (identity, field, value)
            if value is not None:
                by_field[field].append((value, float(expected[field])))
    for field, pairs in by_field.items():
        left, right = np.array(pairs).T
        check_delta(f"effect {field}", left, right, deltas)


def primary_presentation(output, points, effects):
    with (output / "normal_ED_differences-primary.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        fields = list(next(iter(effects.values())))
        writer.writerow(["control", "metric", *fields])
        for control in ("A", "A′", "B"):
            for metric in PRIMARY:
                effect = effects[f"{ED} − {control}", "normal", metric]
                writer.writerow([control, metric, *(effect[key] for key in fields)])
    with (output / "within_model_primary.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        columns = ["model", "condition", "metric", "metric_value", "change_pp",
                   "relative_change_percent", "retention_percent", "ci95_change_low", "ci95_change_high"]
        writer.writerow(columns)
        for i in (0, 2, 3, 1):
            model = MODELS[i]
            for k, condition in enumerate(CONDITIONS):
                for metric in PRIMARY:
                    value = points[i, k, METRICS.index(metric)]
                    if condition == "normal":
                        writer.writerow([model, condition, metric, value, 0.0, 0.0, 100.0, "", ""])
                    else:
                        effect = effects[f"{model}: Shuffle − Normal", condition, metric]
                        writer.writerow([model, condition, metric, value, *[effect[key] for key in (
                            "percentage_point_change", "relative_change_percent", "retention_percent",
                            "ci95_low", "ci95_high")]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--ed-formal-arrays", type=Path, required=True)
    parser.add_argument("--ed-recomputed-arrays", type=Path)
    parser.add_argument("--beauty-index", type=Path)
    parser.add_argument("--verified-ed-replay", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = monotonic()
    root = args.comparison
    matrices, axes, historical_draws, deltas = load_user_tables(root, args.ed_formal_arrays, args.ed_recomputed_arrays)
    projections = None
    if args.beauty_index:
        projections = dict(zip(("scoring_diagnostics", "input_digest_mismatches"),
                               projected_metrics(root, args.beauty_index, args.verified_ed_replay, axes, matrices, deltas),
                               strict=True))
    points = np.mean(matrices, axis=2)
    formal_table = read_metric_csv(root / "official/metrics.csv", ("model", "condition"))
    assert len(formal_table) == 20
    check_delta("all 320 points", points, np.array([[formal_table[m, c] for c in CONDITIONS] for m in MODELS]), deltas)
    with (root / "official/main_item_table.csv").open(newline="", encoding="utf-8") as stream:
        primary = list(csv.DictReader(stream))
    assert len(primary) == 20
    for item in primary:
        assert [float(item[k]) for k in PRIMARY] == [formal_table[item["model"], item["condition"]][METRICS.index(k)] for k in PRIMARY]
    draws, digest = resample(matrices)
    assert digest == REPS_HASH
    with np.load(root / "official/draws.npz", allow_pickle=False) as official:
        assert tuple(official["model"]) == MODELS and tuple(official["condition"]) == CONDITIONS
        assert np.array_equal(official["row_idx"], np.arange(USERS))
        assert all(np.array_equal(official[k], axes[k]) for k in ED_AXIS)
        check_delta("1,600,000 official bootstrap means", draws,
                    official["bootstrap_means"][..., reorder_axis(official["metric"])], deltas)
    check_delta("archived A′/B draws", draws[:, 2:], historical_draws, deltas)
    effects = effect_table(points, draws)
    check_effects(root / "official/effects.csv", effects, deltas)
    args.output.mkdir(exist_ok=False, parents=True)
    primary_presentation(args.output, points, effects)
    result = {
        "status": "PASS", "users": USERS, "user_axis_sha256": AXIS_HASH,
        "points": len(formal_table) * len(METRICS), "effects": len(effects),
        "bootstrap_means": int(draws.size), "replicates": REPLICATES,
        "resampled_index_sha256_little_endian": digest,
        "seed": SEED, "rng": "NumPy PCG64", "numpy_version": np.__version__,
        "points_and_effect_max_absolute_differences": deltas, "tolerance": TOL,
        "input_ed_independent": args.ed_recomputed_arrays is not None,
        "input_ed_independent_identity": None if args.ed_recomputed_arrays is None else files_digest(args.ed_recomputed_arrays),
        "historical_projection_checks": projections, "elapsed_seconds": monotonic() - start}
    (args.output / "statistics-audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
