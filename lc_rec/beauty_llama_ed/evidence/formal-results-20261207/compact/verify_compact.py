"""Independently score the entire compact package and replay its paired statistics."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from audit_statistics import (
    MODELS, REPS_HASH, TOL, check_delta, check_effects, effect_table, load_user_tables,
    read_metric_csv, reorder_axis, resample,
)
from capture_predictions import BEAMS, FROZEN_AXIS, FROZEN_REPLAY, MODES, USERS, compact, file_identity, read, require
from compact_results import Projection, line_json
from recompute_metrics import score


def candidate_audit(root, stored, reference=None, export=None):
    evidence = root / "evidence"
    expected = read(evidence / "generation-completion.json")["files"]
    expected_diag = read(evidence / "ed-independent-recompute.json")["candidate_diagnostics"]
    capture_receipt = read(evidence / "candidate-chunk-receipts.json")
    chunks = capture_receipt["chunks"]
    catalog = Counter(tuple(tokens) for tokens in stored.index.values())
    digests = [hashlib.sha256() for _ in MODES]
    sizes = [0] * len(MODES)
    diagnostics = {mode: Counter() for mode in MODES}
    projection = hashlib.sha256()
    replay = hashlib.sha256()
    chunk_sha = [hashlib.sha256() for _ in MODES]
    chunk_size = [0] * len(MODES)
    chunk_timing = [0.] * len(MODES)
    chunk_identities = [0] * len(MODES)
    values = np.empty_like(stored.metrics[1])
    ranks = np.empty_like(stored.ed_first_rank)
    if export is not None:
        export.mkdir(exist_ok=False, parents=True)
    with ExitStack() as stack:
        output = [stack.enter_context((export / f"{mode}.jsonl").open("xb")) for mode in MODES] if export else []
        original_candidates = original_replay = None
        if reference is not None:
            capture = reference / "metrics/capture"
            original_candidates = stack.enter_context(gzip.open(capture / "candidates.jsonl.gz", "rb"))
            original_replay = stack.enter_context(gzip.open(capture / "frozen/inputs.jsonl.gz", "rb"))
        for i in range(USERS):
            row, frozen, slots = stored.row(i)
            typed_row = (compact(row) + "\n").encode()
            replay_row = line_json(frozen)
            projection.update(typed_row)
            replay.update(replay_row)
            if reference is not None:
                require(typed_row == original_candidates.readline(), i, "original ED projection bytes")
                require(replay_row == original_replay.readline(), i, "original V2 replay bytes")
            target = tuple(stored.index[row[2]])
            for j, mode in enumerate(MODES):
                generated = stored.raw_row(row, j, slots)
                encoded = (json.dumps(generated, ensure_ascii=False, allow_nan=False) + "\n").encode()
                digests[j].update(encoded)
                sizes[j] += len(encoded)
                chunk_sha[j].update(encoded)
                chunk_size[j] += len(encoded)
                chunk_timing[j] += generated["generation_seconds"]
                if output:
                    output[j].write(encoded)
                beams = [tuple(stored.by_token[token] for token in entry[:4]) for entry in row[-1][j][1]]
                is_identity = bool(j and not frozen["conditions"][mode]["input_changed"])
                if is_identity:
                    require(row[-1][0][1:3] == row[-1][j][1:3], i, mode, "identity ranks and scores")
                chunk_identities[j] += int(is_identity)
                diagnostics[mode].update(
                    rows=1, candidates=len(beams), identity_predictions=int(is_identity),
                    outside_catalog=sum(sid not in catalog for sid in beams),
                    duplicate_sids=len(beams) - len(set(beams)), collision_target=int(catalog[target] > 1),
                    collision_candidate=sum(catalog[sid] > 1 for sid in beams),
                )
                rank, values[j, i] = score(beams, target, catalog)
                ranks[j, i] = rank
            if (i + 1) % 32 == 0 or i + 1 == USERS:
                ordinal = i // 32
                chunk = chunks[ordinal]
                require(chunk["ordinal"] == ordinal and chunk["assignment"] ==
                        list(range(32 * ordinal, i + 1)), ordinal, "chunk assignment")
                for j, mode in enumerate(MODES):
                    require(chunk["files"][mode] == {"sha256": chunk_sha[j].hexdigest(), "bytes": chunk_size[j]}
                            and chunk["totals"][mode] == {"seconds": chunk_timing[j],
                                                         "identical_to_normal_rows": chunk_identities[j]},
                            ordinal, mode, "formal chunk stream bytes and totals")
                chunk_sha = [hashlib.sha256() for _ in MODES]
                chunk_size = [0] * len(MODES)
                chunk_timing = [0.] * len(MODES)
                chunk_identities = [0] * len(MODES)
        if reference is not None:
            require(not original_candidates.read(1) and not original_replay.read(1), "source stream length")
    require(replay.hexdigest() == FROZEN_REPLAY["inputs.jsonl"], "frozen V2 JSONL byte identity")
    require(len(chunks) == capture_receipt["chunks_committed"] == (USERS + 31) // 32, "complete chunk count")
    raw_outputs = {}
    for index, mode in enumerate(MODES):
        raw_outputs[mode] = {"sha256": digests[index].hexdigest(), "bytes": sizes[index]}
        require(raw_outputs[mode] == expected[f"{mode}/predictions.rank0.jsonl"], mode,
                "formal published JSONL byte identity", raw_outputs[mode])
        require(diagnostics[mode] == expected_diag[mode], mode, "formal diagnostic counts")
    require(np.array_equal(ranks, stored.ed_first_rank), "all first-hit ranks")
    require(np.array_equal(values.view("<u8"), stored.metrics[1].view("<u8")), "all ED metric values bit for bit")
    point_table = read_metric_csv(evidence / "ed-metrics.csv", ("condition",))
    means = np.array([[math.fsum(column) / USERS for column in values[j].T] for j in range(len(MODES))])
    require(np.array_equal(means, np.array([point_table[(mode,)] for mode in MODES])), "all 80 ED means")
    return values, dict(
        users=USERS, user_axis_sha256=FROZEN_AXIS, user_condition_rows=USERS * len(MODES),
        candidate_count=USERS * len(MODES) * BEAMS, ed_metric_values=values.size, ed_metric_max_abs=0.0,
        ed_means=means.size, ed_first_ranks_equal=True, diagnostic_counts=diagnostics,
        frozen_replay_sha256=replay.hexdigest(), prior_projection_uncompressed_sha256=projection.hexdigest(),
        old_archive_streams_compared_byte_for_byte=reference is not None,
        verified_chunks=len(chunks), verified_chunk_streams=len(chunks) * len(MODES),
        formal_prediction_streams_reconstructed_byte_for_byte=raw_outputs,
    )


def statistical_audit(root, stored, recomputed, reference=None):
    evidence = root / "evidence"
    models = stored.metrics.copy()
    models[1] = recomputed
    # Match point_estimates in the frozen reference. Reduction order matters
    # when a small baseline is used as a denominator for percent change.
    points = np.array([[[math.fsum(column) / USERS for column in condition.T]
                        for condition in model] for model in models])
    formal = read_metric_csv(evidence / "comparison-metrics.csv", ("model", "condition"))
    require(len(formal) == len(MODELS) * len(MODES), "formal mean table")
    discrepancies = {}
    check_delta("formal means", points, np.array([[formal[m, c] for c in MODES] for m in MODELS]), discrepancies)
    draws, indices = resample(models)
    require(indices == REPS_HASH, "formal bootstrap indices")
    effects = effect_table(points, draws)
    check_effects(evidence / "comparison-effects.csv", effects, discrepancies)
    if reference is not None:
        old = reference / "comparison"
        original, _, _, _ = load_user_tables(old, reference / "metrics/capture/official/arrays.npz", None)
        require(np.array_equal(models.view("<u8"), original.view("<u8")),
                "all original ED and historical metric bits")
        with np.load(old / "official/draws.npz", allow_pickle=False) as archived:
            require(tuple(archived["condition"]) == MODES and tuple(archived["model"]) == MODELS and
                    np.array_equal(archived["row_idx"], np.arange(USERS)), "archived resample axes")
            check_delta("formal bootstrap means", draws,
                        archived["bootstrap_means"][..., reorder_axis(archived["metric"])], discrepancies)
        with np.load(old / "historical/arrays.npz", allow_pickle=False) as archived:
            check_delta("archived A-prime/B bootstrap means", draws[:, 2:],
                        archived["bootstrap_means"][..., reorder_axis(archived["metric"])], discrepancies)
    return dict(
        derived_metrics_preserved=stored.metrics.size, historical_user_metrics=stored.metrics[[0, 2, 3]].size,
        checked_condition_means=points.size, checked_effects=len(effects), derived_draw_means=draws.size,
        archived_draws_compared=reference is not None, max_abs=discrepancies, comparison_tolerance=TOL,
        archived_user_metrics_compared_bit_for_bit=reference is not None,
        user_metric_matrix_sha256=hashlib.sha256(models.astype("<f8").tobytes()).hexdigest(),
        indices_sha256=indices, rebuilt_draws_ordered_f64_sha256=hashlib.sha256(draws.astype("<f8").tobytes()).hexdigest(),
        numpy_version=np.__version__,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--original", type=Path, help="Optional verified full archive extraction for literal cross-checks")
    parser.add_argument("--export-generated", type=Path, help="Optional new directory for five original JSONL streams")
    args = parser.parse_args()
    root = args.root
    evidence = root / "evidence"
    chain = read(root / "runtime/raw/output/complete.json")
    for receipt, key in (("generation-completion.json", "generation"),
                         ("comparison-completion.json", "comparison"), ("ed-metrics-completion.json", "metrics")):
        require(file_identity(evidence / receipt)["sha256"] == chain[key], key, "formal receipt binding")
    require(file_identity(evidence / "ed-metrics.csv") ==
            {key: value for key, value in read(evidence / "ed-metrics-completion.json")["files"]["metrics.csv"].items()
             if key != "path"}, "formal ED table identity")
    for name in ("effects", "metrics"):
        require(file_identity(evidence / f"comparison-{name}.csv") ==
                {key: value for key, value in read(evidence / "comparison-completion.json")["files"][f"{name}.csv"].items()
                 if key != "path"}, name, "formal table identity")
    stored = Projection(root / "data")
    matrices, candidates = candidate_audit(root, stored, args.original, args.export_generated)
    statistics = statistical_audit(root, stored, matrices, args.original)
    audit_path = evidence / "repack-audit.json"
    if audit_path.is_file():
        audited = read(audit_path)
        for field in ("prior_projection_uncompressed_sha256", "formal_prediction_streams_reconstructed_byte_for_byte"):
            require(candidates[field] == audited["candidates"][field], field, "audited candidate identity")
        for field in ("user_metric_matrix_sha256", "indices_sha256"):
            require(statistics[field] == audited["statistics"][field], field, "audited statistical input identity")
    print(json.dumps(dict(status="PASS", candidates=candidates, statistics=statistics), indent=2))


if __name__ == "__main__":
    main()
