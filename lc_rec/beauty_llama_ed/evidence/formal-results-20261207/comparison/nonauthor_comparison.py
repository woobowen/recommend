#!/usr/bin/env python3
"""Non-author cross-check of historical input pairing and key published effects."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

USERS = 22363
CONDITIONS = ("normal", "shuffle2", "shuffle3a", "shuffle3b", "shuffle4")
MODELS = ("A", "A′", "B", "LETTER-Beauty-LLaMA-ED")
ED = MODELS[-1]
PRIMARY = [f"{measure}@{k}" for measure in ("ItemHit", "ItemNDCG") for k in (5, 10, 20)]
TAGS = {"A": "A", "A′": "Aprime", "B": "B"}


def dictionary(path, keys):
    with path.open(newline="") as source:
        return {tuple(r[key] for key in keys): r for r in csv.DictReader(source)}


def indexed(primary, model, condition):
    return np.array([float(primary[model, condition][metric]) for metric in PRIMARY])


def analyze(capture, comparison, result_path):
    official = comparison / "official"
    candidate_root = comparison / "historical" / "candidates"
    ed = np.load(capture / "official" / "arrays.npz", allow_pickle=False)
    user_id = ed["user_id"]
    target_sid = ed["target_sid"]
    expected_input = np.empty((5, USERS, 32), dtype=np.uint8)
    with gzip.open(capture / "frozen" / "inputs.jsonl.gz", "rb") as source:
        for i, text in enumerate(source):
            row = json.loads(text)
            assert row["row_idx"] == i
            assert row["user_id"] == user_id[i] and row["target"] == target_sid[i]
            for mode, digest in enumerate([row["original_sha256"], *(row["conditions"][key]["input_sha256"]
                                                for key in CONDITIONS[1:])]):
                expected_input[mode, i] = np.frombuffer(bytes.fromhex(digest), dtype=np.uint8)
        assert i + 1 == USERS
    history = {}
    index = json.loads((capture / "frozen" / "Beauty.index.json").read_bytes())
    symbol_ids = {symbol: token for token, symbol in enumerate(
        sorted({token for sid in index.values() for token in sid}), start=32000)}
    allowed = [np.unique([symbol_ids[sid[pos]] for sid in index.values()]) for pos in range(4)]
    for model, tag in TAGS.items():
        with np.load(candidate_root / f"{tag}.npz", allow_pickle=False) as raw:
            assert str(raw["model"]) == model and tuple(raw["condition"]) == CONDITIONS
            for name in ("row_idx", "user_id", "target_item_id", "target_sid"):
                assert np.array_equal(raw[name], ed[name])
            assert np.array_equal(raw["input_nonpadding_tokens_sha256"], expected_input)
            ids = raw["generated_token_ids"]
            scores = raw["sequence_score"]
            assert ids.shape == (5, USERS, 20, 5) and scores.shape == ids.shape[:-1]
            assert all(np.isin(ids[..., pos], slot).all() for pos, slot in enumerate(allowed))
            assert (ids[..., 4] == 2).all() and np.isfinite(scores).all()
            assert np.array_equal(raw["sorted_generation_order"], (-scores).argsort(kind="stable", axis=2))
            history[model] = {
                "verified_candidate_count": int(np.prod(scores.shape)),
                "verified_user_condition_input_fingerprints": int(np.prod(expected_input.shape[:-1])),
                "source_receipt": json.loads(str(raw["source_receipts"])),
            }

    primary = dictionary(official / "main_item_table.csv", ("model", "condition"))
    effects = dictionary(official / "effects.csv", ("comparison", "condition", "metric"))
    assert len(primary) == 20 and len(effects) == 944
    point_changes = {model: np.vstack([indexed(primary, model, cond) - indexed(primary, model, "normal")
                                      for cond in CONDITIONS[1:]]) for model in MODELS}
    assert all((indexed(primary, ED, "normal") < indexed(primary, model, "normal")).all() for model in TAGS)
    assert all((point_changes[ED] > point_changes[model]).all() for model in ("A", "A′"))
    assert all((indexed(primary, ED, cond) < indexed(primary, "B", cond)).all() for cond in CONDITIONS)
    for ctrl in ("A", "A′"):
        for cond in ("shuffle3a", "shuffle4"):
            assert (indexed(primary, ED, cond) > indexed(primary, ctrl, cond)).all()
        assert (indexed(primary, ED, "shuffle2") < indexed(primary, ctrl, "shuffle2")).all()
    for cond in CONDITIONS[1:]:
        for metric in PRIMARY:
            e = effects[f"{ED}: Shuffle − Normal", cond, metric]
            assert float(e["ci95_low"]) <= 0. <= float(e["ci95_high"])
    positive_ci = {model: [sum(float(effects[f"Difference in change: {ED} − {model}", cond, k]["ci95_low"]) > 0.
                               for k in PRIMARY) for cond in CONDITIONS[1:]] for model in TAGS}
    assert sum(positive_ci["A"]) == 23 and sum(positive_ci["A′"]) == 24 and positive_ci["B"] == [2, 5, 4, 6]

    # Form each user's contrast before drawing indices. The formal program
    # instead bootstraps all model cells then subtracts their bootstrap means.
    selected = ["ItemHit@20", "ItemNDCG@20"]
    ed_idx = [ed["metric"].tolist().index(key) for key in selected]
    ed_values = np.take(ed["per_user_values"], ed_idx, axis=2)
    histdir = comparison / "historical"
    with np.load(histdir / "arrays.npz", allow_pickle=False) as ab:
        idx = [ab["metric"].tolist().index(key) for key in selected]
        a_prime, b = np.take(ab["per_user_values"], idx, axis=3)
    a = []
    for cond in CONDITIONS:
        with np.load(histdir / f"cpu-eval-{cond}-r0" / "primary" / "per_user_metrics.npz", allow_pickle=False) as raw:
            idx = [raw["keys"].tolist().index(key) for key in selected]
            a.append(raw["values"][:, idx])
    a = np.stack(a)
    delta = ed_values[4] - ed_values[0]
    series = np.hstack([delta - (value[4] - value[0]) for value in (a, a_prime, b)] +
                       [ed_values[4] - b[4]])
    rng = np.random.Generator(np.random.PCG64(20261113))
    digest = hashlib.sha256()
    draws = np.empty((5000, series.shape[1]))
    for i in range(len(draws)):
        sample = rng.integers(USERS, size=USERS, dtype=np.int64)
        digest.update(sample.astype("<i8", copy=False).tobytes())
        draws[i] = series[sample].mean(axis=0)
    assert digest.hexdigest() == "2c3905c7666c8639a02c2836cf34217c6d49d0753de1a25f81cec5c1bd2b031d"
    names = [f"Difference in change: {ED} − {model}" for model in TAGS] + [f"{ED} − B"]
    direct = np.vstack((series.mean(axis=0), np.quantile(draws, [.025, .975], axis=0))).T
    recorded = np.array([[float(effects[label, "shuffle4", metric][col])
                          for col in ("absolute_change", "ci95_low", "ci95_high")]
                         for label in names for metric in selected])
    max_delta = float(np.abs(direct - recorded).max())
    assert max_delta <= 1e-13
    checks = [
        dict(contrast=label, metric=metric, point=point, low=lo, high=hi)
        for (label, metric), (point, lo, hi) in zip(((n, k) for n in names for k in selected), direct, strict=True)
    ]
    result = dict(status="PASS", verified_projection=history, positive_95ci_did_counts=positive_ci,
                  resampling_index_sha256=digest.hexdigest(), selected_contrasts=checks,
                  max_direct_effect_absolute_delta=max_delta)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "comparison", "result"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    analyze(args.capture, args.comparison, args.result)
