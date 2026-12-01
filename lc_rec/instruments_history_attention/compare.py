"""Independently score Instruments B raw beams and compare the fixed LETTER A and B models."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

from lc_rec.beauty_history_attention import aprime_results as beauty
from lc_rec.beauty_history_attention.identity import IDENTITY_FILE, json_digest
from lc_rec.beauty_history_attention.prediction_store import SPEC, fsync_dir, verify_final, write_json
from lc_rec.shuffle_v2 import core, independent_beauty_review as score

from .settings import HISTORY_RESULTS as A_RESULTS, MODEL_REVISION, PROFILE, REPLAY_SHA, USERS

LC_REC = Path(__file__).resolve().parents[1]
BEAUTY_METRICS = LC_REC / "beauty_history_attention/evidence/aprime-results-20261201/metrics.csv"
BEAUTY_SHA = "19bd497a2959008d6b9bd85193a86619a1b623d90a435ee0d1e1ff5911ab5e32"
A_FILES = {
    "review-export-manifest.json": "ace94657387109f5af97786f69bd3675b63e9a73fbd3614920d2695dd2ea0710",
    "metrics.csv": "ffa5e3e3aa25a918be9e0a3c6bbb3dd6e38e5eef50a63a7d8f5c21921328a7f9",
    "summary.json": "27b8eee0588a498ef6cf6f88b6fca333622c7a5b5c1850a074f9d7788fcfdb28",
    "arrays.npz": "c06cd5bc6fc91bc0a8e138044aaffd5328e7cb0426c2a64c3c4a5d833e339731",
}
REPLAY = {name: REPLAY_SHA[name] for name in ("audit.json", "inputs.jsonl")}
AXIS = "1daf63ce4c77b0265777a46b61939006aafab0276b9106c742de602c8c7e867a"
TEST_ASSIGNMENT = "fc56a36be7d27e20783eb0e8f07430a35919dadd13db8661ad34c3085cb216ec"
MODES, METRICS, BEAMS = score.MODES, score.METRICS, score.BEAMS
TOLERANCE = score.TOLERANCE
require, identity, checked_file = beauty.require, beauty.identity, beauty.checked_file
read = score.read


def fixed_file(path, digest):
    actual = identity(path)
    require(actual["sha256"] == digest, ("frozen file", path))
    return actual


def load_inputs(data_root, replay_dir):
    data = {}
    for key, digest in PROFILE.assets.items():
        path = data_root / f"Instruments.{key}.json"
        fixed_file(path, digest)
        data[key] = read(path)
    index, interactions = data["index"], data["inter"]
    catalog = {item: "".join(parts) for item, parts in index.items()}
    multiplicities = Counter(catalog.values())
    require(set(catalog) == set(data["item"]) and len(catalog) == PROFILE.items
            and len(multiplicities) == PROFILE.distinct_sids,
            "Instruments catalog or SID collision counts")
    require(len(interactions) == USERS and core.canonical_sha256(list(interactions)) == AXIS,
            "Instruments user axis")
    files = {name: fixed_file(replay_dir / name, digest) for name, digest in REPLAY.items()}
    audit = read(replay_dir / "audit.json")
    require(audit["status"] == "PASS_CPU_V2_FULL" and audit["user_axis_sha256"] == AXIS
            and audit["tokenizer_vocab_sha256"] == PROFILE.vocab_sha256
            and audit["manifest_sha256"] == REPLAY["inputs.jsonl"], "Instruments V2 replay binding")
    symbols = audit["token_ids"]
    allowed = [{symbols[parts[slot]]: parts[slot] for parts in index.values()} for slot in range(4)]
    with (replay_dir / "inputs.jsonl").open("rb") as stream:
        replay = list(map(json.loads, stream))
    records = tuple((uid, str(items[-1]), catalog[str(items[-1])]) for uid, items in interactions.items())
    for i, (row, (uid, item, target)) in enumerate(zip(replay, records, strict=True)):
        require((row["row_idx"], row["user_id"], row["target"]) == (i, uid, target)
                and row["visible_history_length"] == len(interactions[uid][:-1][-20:])
                and row["conditions"]["shuffle3a"]["permutation_ids"] ==
                row["conditions"]["shuffle3b"]["permutation_ids"], ("replay axis or pairing", i))
    return records, multiplicities, allowed, symbols, replay, files


def historical_table(path):
    identities = {name: fixed_file(path / name, digest) for name, digest in A_FILES.items()}
    with (path / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    require([row["condition"] for row in rows] == list(MODES)
            and all(set(row) == {"condition", *METRICS} for row in rows), "A metric axes")
    table = np.asarray([[float(row[key]) for key in METRICS] for row in rows], dtype=np.float64)
    require(np.isfinite(table).all(), "A aggregate metrics")
    return table, identities


def history_raw(root, results, inputs, table):
    """Verify lossless exported A beams, final input IDs and independently scored metrics."""
    records, sizes, allowed, _, replay, _ = inputs
    manifest = read(results / "review-export-manifest.json")
    require(manifest["user_axis_sha256"] == AXIS and manifest["conditions_axis"] == list(MODES)
            and manifest["fixed_inputs"]["cpu-inputs.jsonl"]["sha256"] == REPLAY["inputs.jsonl"],
            "A export input axis")
    keys = ("beam_dictionary_indices", "sequence_scores", "sorted_generation_order",
            "ranked_relevance", "input_token_ids", "input_nonpadding_tokens")
    arrays, files = {}, {}
    for key in keys:
        name = key + ".npy"
        claim = manifest["array_files"][name]
        path = root / name
        files[name] = checked_file(path, claim)
        data = np.load(path, allow_pickle=False, mmap_mode="r")
        require(list(data.shape) == claim["shape"] and data.dtype.str == claim["dtype"], ("A array axes", name))
        arrays[key] = data
    dictionary_path = root / "beam_dictionary.json"
    files[dictionary_path.name] = checked_file(dictionary_path, manifest["beam_dictionary"])
    sids = []
    for sid, suffix, tokens, eos in read(dictionary_path):
        require(suffix.strip().replace(" ", "") == sid and eos == 4 and len(tokens) >= 5 and tokens[4] == 2
                and all(token in (0, 2) for token in tokens[5:])
                and "".join(slot.get(token, "\0") for slot, token in zip(allowed, tokens[:4], strict=True)) == sid,
                ("A beam dictionary token identity", sid))
        sids.append(sid)
    candidates, scores, order, relevance, ids, lengths = (arrays[key] for key in keys)
    require(len(sids) == manifest["beam_dictionary"]["rows"] and candidates.max() < len(sids)
            and np.isfinite(scores).all() and np.array_equal(np.argsort(-scores, kind="stable", axis=2), order),
            "A beam scores or order")
    ranked = np.take_along_axis(candidates, order, axis=2)
    matrix = np.empty((len(MODES), USERS, len(METRICS)), dtype=np.float64)
    for k, mode in enumerate(MODES):
        for i, ((_, _, target), replay_row) in enumerate(zip(records, replay, strict=True)):
            length = lengths[k, i]
            expected = replay_row["original_sha256"] if not k else replay_row["conditions"][mode]["input_sha256"]
            require(length == replay_row["encoded_length"] and
                    core.canonical_sha256(ids[k, i, :length].tolist()) == expected, ("A input and replay", mode, i))
            ranked_sids = [sids[j] for j in ranked[k, i]]
            require([int(sid == target) for sid in ranked_sids] == relevance[k, i].tolist(),
                    ("A raw candidate relevance", mode, i))
            matrix[k, i], _ = score.row_metrics(ranked_sids, target, sizes)
    with np.load(results / "arrays.npz", allow_pickle=False) as archived:
        columns = archived["keys"].tolist()
        require(set(columns) == set(METRICS) and archived["condition"].tolist() == list(MODES)
                and archived["user_axis_sha256"].item() == AXIS
                and np.array_equal(archived["row_idx"], np.arange(USERS)), "A stored per-user axes")
        user_delta = score.difference(matrix, archived["per_user_values"][:, :, [columns.index(key) for key in METRICS]])
    point_delta = score.difference(np.asarray([score.point_estimates(values) for values in matrix]), table)
    require(max(user_delta, point_delta) <= TOLERANCE, ("A independent score mismatch", user_delta, point_delta))
    return matrix, ids, dict(files=files, candidates=len(MODES) * USERS * BEAMS,
                             matched_replay_input_rows=len(MODES) * USERS, max_per_user_error=user_delta,
                             max_aggregate_error=point_delta)


def generation_and_metrics(args, sid_symbols):
    durable = (args.generation / SPEC).is_file()
    require(durable or args.purpose == "preflight", "formal comparison requires durable generation")
    root = args.generation / "final" if durable else args.generation
    generation = verify_final(args.generation) if durable else read(root / "generation.json")
    completion = read(args.metrics / "completion.json")
    require(completion["schema"] == 1, "metric completion schema")
    members = completion["files"]

    def checked_metric(name):
        path = args.metrics / name
        checked_file(path, members[name])
        return path

    report = read(checked_metric("summary.json"))
    status = "PASS" if args.purpose == "formal" else "PREFLIGHT_INTERFACE_PASS"
    metric_status = "PASS_V2_EVALUATION" if args.purpose == "formal" else "PASS_PREFLIGHT_METRICS"
    checkpoint = generation["history_attention"]
    tokenizer = checkpoint["tokenizer_identity"]
    checkpoint_hash = generation["checkpoint_manifest_sha256"]
    data_identity = {key: claim["sha256"] for key, claim in generation["data_identity"].items()}
    generation_identity = identity(root / "generation.json")
    generation_completion = identity(root / "completion.json") if durable else None
    require(generation["status"] == status and report["status"] == metric_status and generation["backend"] == "eager"
            and checkpoint["dataset"] == PROFILE.dataset and checkpoint["mode"] == "bidirectional"
            and checkpoint["experiment_id"] == PROFILE.experiment_id and checkpoint["model_revision"] == MODEL_REVISION
            and tokenizer["token_to_id_sha256"] == json_digest(sid_symbols)
            and tokenizer["vocab_size"] == PROFILE.vocab_size and tokenizer["pad_token_id"] == 0
            and checkpoint["data_identity"] == data_identity == PROFILE.assets
            and checkpoint["run_commit"] == (args.checkpoint_commit or args.run_commit)
            and checkpoint["checkpoint_purpose"] == generation["purpose"] == args.purpose
            and generation["RUN_COMMIT"] == report["run_commit"] == report["evaluation_commit"] == args.run_commit
            and generation["cpu_manifest_sha256"] == REPLAY["inputs.jsonl"]
            and report["checkpoint"] == checkpoint and report["generation_sha256"] == generation_identity["sha256"]
            and report["generation_completion_sha256"] == (generation_completion["sha256"] if durable else None)
            and checkpoint_hash == generation["adapter_files"][IDENTITY_FILE]["sha256"]
            and checkpoint["adapter_sha256"] == generation["adapter_files"]["adapter_model.bin"]["sha256"]
            and report["condition_count"] == len(MODES), "B prediction/evaluation/checkpoint scope")
    assignment = read(args.generation / SPEC)["assignment"] if durable else generation["preflight_assignment"]
    require(assignment and len(set(assignment)) == len(assignment)
            and all(type(i) is int and 0 <= i < USERS for i in assignment)
            and core.canonical_sha256(assignment) == generation["assignment_sha256"]
            and len(assignment) == generation["assigned_users"] == report["users_per_condition"], "B assignment")
    if args.purpose == "formal":
        require(len(assignment) == USERS and generation["assignment_sha256"] == TEST_ASSIGNMENT
                and generation["prediction_binding"]["user_axis_sha256"] == AXIS,
                "incomplete formal B axis")
        checked_metric("paired/summary.json")
        checked_metric("paired/arrays.npz")
    binding = dict(generation=generation_identity, generation_completion=generation_completion,
                   metrics_completion=identity(args.metrics / "completion.json"), checkpoint=checkpoint,
                   checkpoint_manifest_sha256=checkpoint_hash, assignment_sha256=generation["assignment_sha256"])
    return root, assignment, checked_metric, binding


def check_b_input(row, replay, mode, sid_tokens):
    trace = row["shuffle"]
    i, ids = row["row_idx"], row["input_token_ids"]
    expected = (dict(input_sha256=replay["original_sha256"], input_changed=False, permutation_ids=[])
                if mode == "normal" else replay["conditions"][mode])
    require(trace["mode"] == mode and trace["row_idx"] == i and row["prompt_id"] == row["rank"] == 0
            and row["original_callback_verified_all_tokens"] is True
            and trace["cpu_manifest_sha256"] == REPLAY["inputs.jsonl"]
            and (trace["input_changed"], trace["shuffled_sha256"], trace["permutation_ids"]) ==
            (expected["input_changed"], expected["input_sha256"], expected["permutation_ids"])
            and trace["original_sha256"] == replay["original_sha256"]
            and trace["history_group_count"] == replay["visible_history_length"], (mode, i, "B replay metadata"))
    if mode != "normal":
        require(all(trace[key] == value for key, value in core.mode_metadata(mode).items()), (mode, i, "V2 mode"))
    prefill = trace["actual_prefill"]
    history = [token in sid_tokens for token in ids]
    require(len(ids) == row["input_nonpadding_tokens"] == replay["encoded_length"]
            and sum(history) == replay["visible_history_length"] * 4
            and core.canonical_sha256(ids) == prefill["input_sha256"] == expected["input_sha256"]
            and core.canonical_sha256([1] * len(ids)) == prefill["attention_mask_sha256"] ==
            trace["attention_mask_sha256"] == replay["attention_mask_sha256"]
            and core.canonical_sha256(history) == prefill["history_sid_mask_sha256"] == trace["history_sid_mask_sha256"]
            and core.canonical_sha256(list(range(len(ids)))) == prefill["position_ids_sha256"]
            and prefill["cache_length"] == 0 and prefill["beam_expansion"] == BEAMS,
            (mode, i, "B model-boundary input"))
    return ids


def official_b_values(checked_metric, mode, assignment, purpose):
    if purpose == "preflight":
        sample = read(checked_metric(mode + ".json"))["sample"]
        require([r["row_idx"] for r in sample] == assignment, ("B metric sample axis", mode))
        return np.asarray([[r["metrics"][key] for key in METRICS] for r in sample])
    path = checked_metric(f"{mode}/primary/per_user_metrics.npz")
    with np.load(path, allow_pickle=False) as official:
        columns = official["keys"].tolist()
        require(set(columns) == set(METRICS) and official["user_axis_sha256"].item() == AXIS
                and np.array_equal(official["row_idx"], np.arange(USERS)), ("B metrics axes", mode))
        return official["values"][np.asarray(assignment)][:, [columns.index(key) for key in METRICS]]


def score_b(args, inputs, a_ids):
    """Check actual B tokens and raw scores before comparing numerically against the official evaluator."""
    records, sizes, allowed, symbols, replay, _ = inputs
    root, assignment, checked_metric, binding = generation_and_metrics(args, symbols)
    matrix = np.empty((len(MODES), len(assignment), len(METRICS)), dtype=np.float64)
    first_ranks = np.empty(matrix.shape[:2], dtype=np.int64)
    normal = {}
    diagnostics = {}
    identity_users = {i for i in assignment if any(not c["input_changed"] for c in replay[i]["conditions"].values())}
    sid_tokens = set(symbols.values())
    for k, mode in enumerate(MODES):
        path = root / mode / "predictions.rank0.jsonl"
        identical = invalid = duplicate = collision = 0
        digest, size = sha256(), 0
        with path.open("rb") as stream:
            for offset, (i, raw) in enumerate(zip(assignment, stream, strict=True)):
                digest.update(raw)
                size += len(raw)
                row = json.loads(raw)
                require((row["row_idx"], row["user_id"], row["target_item_id"], row["target"]) == (i, *records[i]),
                        ("B row, target or user", mode, i))
                ids = check_b_input(row, replay[i], mode, sid_tokens)
                require(a_ids is None or np.array_equal(ids, a_ids[k, i, :len(ids)]),
                        ("A and B final input differs", mode, i))
                matrix[k, offset], first_ranks[k, offset], ranked = beauty.score_row(row, allowed, sizes)
                invalid += sum(sid not in sizes for sid in ranked)
                duplicate += BEAMS - len(set(ranked))
                collision += sum(sizes.get(sid, 0) > 1 for sid in ranked)
                if k == 0 and i in identity_users:
                    normal[i] = row["candidates"], row["sorted_generation_order"]
                if k and not row["shuffle"]["input_changed"]:
                    require((row["candidates"], row["sorted_generation_order"]) == normal[i],
                            ("B identity input differs from B Normal", mode, i))
                    identical += 1
        official = official_b_values(checked_metric, mode, assignment, args.purpose)
        err = score.difference(matrix[k], official)
        require(err <= TOLERANCE, ("B independent per-user metric differs", mode, err))
        pred_identity = dict(path=str(path), sha256=digest.hexdigest(), bytes=size)
        if args.purpose == "preflight":
            require(read(checked_metric(mode + ".json"))["predictions_sha256"] == pred_identity["sha256"],
                    ("B prediction/evaluator link", mode))
        else:
            expected = read(root / "completion.json")["files"][f"{mode}/predictions.rank0.jsonl"]
            require(all(pred_identity[key] == expected[key] for key in ("sha256", "bytes")),
                    ("B raw prediction changed during scoring", mode))
            official_summary = read(checked_metric(f"{mode}/primary/metrics.json"))
            official_point = [official_summary["metrics"][key] for key in METRICS]
            require(score.difference(score.point_estimates(matrix[k]), official_point) <= TOLERANCE,
                    ("B independent aggregate metric differs", mode))
            top = official_summary["sid_statistics"][str(BEAMS)]
            require((top["invalid"], top["duplicates"], top["colliding"]) == (invalid, duplicate, collision),
                    ("B independent full-beam diagnostics differ", mode))
        diagnostics[mode] = dict(raw_predictions=pred_identity, users=len(assignment), candidates=len(assignment) * BEAMS,
                                 identical_to_b_normal=identical, max_per_user_error=err, invalid=invalid,
                                 duplicates=duplicate, colliding=collision)
    return matrix, first_ranks, assignment, {**binding, "conditions": diagnostics}


def interval_rows(tables, draws):
    def rows(comparison, mode, left, right, left_draw=None, right_draw=None, *, relative=True):
        delta = right - left
        ci = (None if left_draw is None or right_draw is None else
              np.percentile(right_draw - left_draw, (2.5, 97.5), axis=0, method="linear"))
        return [dict(comparison=comparison, condition=mode, metric=key, left=float(left[j]), right=float(right[j]),
                     absolute_change=float(delta[j]), percentage_point_change=float(delta[j] * 100),
                     relative_change_percent=float(delta[j] * 100 / left[j]) if relative and left[j] else None,
                     ci95_low=float(ci[0, j]) if ci is not None else None,
                     ci95_high=float(ci[1, j]) if ci is not None else None) for j, key in enumerate(METRICS)]

    output = []
    for label, values in tables.items():
        model_draws = draws.get(label)
        for k, mode in enumerate(MODES[1:], 1):
            output.extend(rows(f"{label}: Shuffle - Normal", mode, values[0], values[k],
                               None if model_draws is None else model_draws[:, 0],
                               None if model_draws is None else model_draws[:, k]))
        output.extend(rows(f"{label}: Shuffle3b - Shuffle3a", "shuffle3b", values[2], values[3],
                           None if model_draws is None else model_draws[:, 2],
                           None if model_draws is None else model_draws[:, 3]))
    if "A" not in tables:
        return output
    a, b = tables["A"], tables["B"]
    ad, bd = draws.get("A"), draws.get("B")
    for k, mode in enumerate(MODES):
        output.extend(rows("B - A", mode, a[k], b[k], None if ad is None else ad[:, k],
                           None if bd is None else bd[:, k]))
        if k:
            output.extend(rows("Difference in differences", mode, a[k] - a[0], b[k] - b[0],
                               None if ad is None else ad[:, k] - ad[:, 0],
                               None if bd is None else bd[:, k] - bd[:, 0], relative=False))
    return output


def load_beauty_table(path):
    source = fixed_file(path, BEAUTY_SHA)
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    require([(row["model"], row["condition"]) for row in rows] ==
            [(model, mode) for model in ("A", "A′", "B") for mode in MODES], "Beauty fixed comparison axis")
    return [[float(row[key]) for key in METRICS] for row in rows[len(MODES):]], source


def cross_dataset_tables(instruments, path):
    raw, identity = load_beauty_table(path)
    beauty_a, beauty_b = np.asarray(raw, dtype=np.float64).reshape(2, len(MODES), len(METRICS))
    rows = []
    for dataset, a, b in (("Beauty A′/B", beauty_a, beauty_b),
                          ("Instruments historical A/B", instruments["A"], instruments["B"])):
        for k, mode in enumerate(MODES):
            for j, metric in enumerate(METRICS):
                normal_a, normal_b = a[0, j], b[0, j]
                rows.append(dict(dataset_comparison=dataset, condition=mode, metric=metric,
                                 a=float(a[k, j]), b=float(b[k, j]),
                                 b_minus_a_pp=float(100 * (b[k, j] - a[k, j])),
                                 a_retained_percent=float(100 * a[k, j] / normal_a) if normal_a else None,
                                 b_retained_percent=float(100 * b[k, j] / normal_b) if normal_b else None,
                                 a_shuffle3b_minus_shuffle3a_pp=float(100 * (a[3, j] - a[2, j])),
                                 b_shuffle3b_minus_shuffle3a_pp=float(100 * (b[3, j] - b[2, j]))))
    return rows, identity


def bootstrap(matrices, historical_results, metrics, has_history):
    draws, digest = beauty.condition_bootstrap(matrices)
    summary = read(metrics / "paired/summary.json")
    require(summary["bootstrap"]["draw_indices_sha256_little_endian"] == digest, "B bootstrap draw stream")
    def verify_saved(path, comparison_draws):
        with np.load(path, allow_pickle=False) as saved:
            columns = saved["keys"].tolist()
            require(set(columns) == set(METRICS) and saved["comparison"].tolist() == list(score.PAIR_NAMES),
                    ("paired draw axes", path))
            actual = np.stack([comparison_draws[:, right] - comparison_draws[:, left]
                               for left, right in score.PAIRS])
            delta = score.difference(actual, saved["bootstrap_difference_means"][:, :,
                                            [columns.index(key) for key in METRICS]])
        require(delta <= TOLERANCE, ("paired draw verification", path, delta))
        return delta

    errors = {"B": verify_saved(metrics / "paired/arrays.npz", draws[:, -1])}
    if has_history:
        history = read(historical_results / "summary.json")
        require(history["bootstrap"]["draw_indices_sha256_little_endian"] == digest,
                "archived A bootstrap draw stream")
        errors["A"] = verify_saved(historical_results / "arrays.npz", draws[:, 0])
    details = dict(rng="NumPy PCG64", seed=score.BOOTSTRAP_SEED, replicates=score.REPLICATES, replacement=True,
                   draw_indices_sha256_little_endian=digest, bounds=[2.5, 97.5], percentile_method="linear",
                   multiple_comparison_adjustment=False, saved_within_model_draw_max_abs_error=errors,
                   scope="Fixed trained models, paired user resampling, one fixed instance of Shuffle V2")
    return draws, details


def verify_output(args):
    root = args.output
    require(root.is_dir() and not root.is_symlink(), ("comparison output", root))
    receipt = read(root / "completion.json")
    expected = {"summary.json", "metrics.csv", "effects.csv", "arrays.npz"}
    if args.purpose == "formal":
        expected.add("cross_dataset.csv")
    require(receipt["schema"] == 1 and set(receipt["files"]) == expected and
            {path.name for path in root.iterdir()} == {"completion.json", *expected},
            "comparison inventory")
    for member, claim in receipt["files"].items():
        checked_file(root / member, claim)
    summary = read(root / "summary.json")
    require(summary["run_commit"] == args.run_commit and summary["purpose"] == args.purpose
            and summary["B"]["checkpoint"]["run_commit"] == (args.checkpoint_commit or args.run_commit)
            and summary["historical_raw_present"] == (args.historical_export is not None),
            "comparison scope")
    generated = args.generation / "final" if (args.generation / SPEC).is_file() else args.generation
    checked_file(generated / "generation.json", summary["B"]["generation"])
    checked_file(args.metrics / "completion.json", summary["B"]["metrics_completion"])
    generation_completion = summary["B"]["generation_completion"]
    if generation_completion is not None:
        checked_file(generated / "completion.json", generation_completion)
    return summary


def run(args):
    if os.path.lexists(args.output):
        return verify_output(args)
    score.selftest()
    inputs = load_inputs(args.data_root, args.replay_dir)
    a_table, history_files = historical_table(args.historical_results)
    a_matrix, a_ids, a_raw = None, None, None
    if args.historical_export:
        a_matrix, a_ids, a_raw = history_raw(args.historical_export, args.historical_results, inputs, a_table)
    b_matrix, first_ranks, assignment, b_proof = score_b(args, inputs, a_ids)
    formal = args.purpose == "formal"
    if formal:
        # The historical test sampler has a noncanonical generation order.
        order = np.argsort(assignment)
        assignment = np.asarray(assignment)[order].tolist()
        require(assignment == list(range(USERS)), "formal model comparison requires all canonical row indices")
        b_matrix, first_ranks = b_matrix[:, order], first_ranks[:, order]
    b_table = np.asarray([score.point_estimates(values) for values in b_matrix])
    tables, draws, bootstrap_details = {"B": b_table}, {}, None
    draw_array = np.empty((0, 0, 0, 0), dtype=np.float64)
    stored_matrices = [b_matrix]
    matrix_models = ["B"]
    if formal:
        tables = {"A": a_table, "B": b_table}
        if a_matrix is not None:
            stored_matrices.insert(0, a_matrix)
            matrix_models.insert(0, "A")
        draw_array, bootstrap_details = bootstrap(np.stack(stored_matrices), args.historical_results, args.metrics,
                                                  a_matrix is not None)
        draws = {label: draw_array[:, i] for i, label in enumerate(matrix_models)}
    metrics_rows = [dict(model=model, condition=mode, **dict(zip(METRICS, values[k].tolist(), strict=True)))
                    for model, values in tables.items() for k, mode in enumerate(MODES)]
    summary = dict(status="PASS_INSTRUMENTS_B_COMPARISON" if formal else "PASS_INSTRUMENTS_B_BOUNDED_RECOMPUTE",
                   purpose=args.purpose, run_commit=args.run_commit, users_per_condition=len(assignment),
                   user_axis_sha256=AXIS, replay_files=inputs[-1], A_source=history_files, B=b_proof,
                   A_raw_recompute=a_raw, bootstrap=bootstrap_details, historical_raw_present=a_raw is not None,
                   a_b_exact_final_input_rows=(len(assignment) * len(MODES) if a_ids is not None else 0),
                   cross_model_paired_intervals=formal and a_matrix is not None,
                   interpretation=("Instruments contrasts include attention and execution-path differences. "
                                   "Beauty is an existing implementation-matched A′/B comparison. "
                                   "User intervals cover sampling of fixed models and cannot identify training seed variation."
                                   if formal else "Bounded technical scoring check. No research comparison or intervals."))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{args.output.name}.", dir=args.output.parent) as scratch:
        stage = Path(scratch) / "results"
        stage.mkdir()
        beauty.write_csv(stage / "metrics.csv", metrics_rows)
        beauty.write_csv(stage / "effects.csv", interval_rows(tables, draws))
        if formal:
            cross, beauty_identity = cross_dataset_tables(tables, args.beauty_metrics)
            beauty.write_csv(stage / "cross_dataset.csv", cross)
            summary["beauty_source"] = beauty_identity
        np.savez_compressed(stage / "arrays.npz", model=matrix_models, condition=MODES, metric=METRICS,
                            row_idx=assignment, user_axis_sha256=AXIS, per_user_values=np.stack(stored_matrices),
                            b_first_target_rank=first_ranks, bootstrap_means=draw_array)
        write_json(stage / "summary.json", summary)
        files = {}
        for path in sorted(stage.iterdir()):
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
            files[path.name] = {key: value for key, value in identity(path).items() if key != "path"}
        write_json(stage / "completion.json", dict(schema=1, files=files))
        fsync_dir(stage)
        require(not os.path.lexists(args.output), "comparison output already exists")
        stage.rename(args.output)
        fsync_dir(args.output.parent)
    return verify_output(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("generation", "metrics", "replay-dir", "data-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run-commit", required=True)
    parser.add_argument("--checkpoint-commit", help="Earlier frozen checkpoint commit for a preflight")
    parser.add_argument("--purpose", required=True, choices=("preflight", "formal"))
    parser.add_argument("--historical-export", type=Path)
    parser.add_argument("--historical-results", type=Path, default=A_RESULTS)
    parser.add_argument("--beauty-metrics", type=Path, default=BEAUTY_METRICS)
    args = parser.parse_args()
    if sys.flags.optimize or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Run on CPU with CUDA_VISIBLE_DEVICES empty and Python optimization disabled")
    if not re.fullmatch(r"[0-9a-f]{40}", args.run_commit):
        parser.error("Run commit must be a full Git object ID")
    if args.checkpoint_commit and (args.purpose != "preflight" or not re.fullmatch(r"[0-9a-f]{40}", args.checkpoint_commit)):
        parser.error("A distinct checkpoint commit is supported only for preflight and must be a full Git object ID")
    report = run(args)
    print(json.dumps(dict(status=report["status"], output=str(args.output),
                          exact_a_b_input_rows=report["a_b_exact_final_input_rows"],
                          paired_intervals=report["cross_model_paired_intervals"]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
