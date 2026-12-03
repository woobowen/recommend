"""Budget extrapolation from the actual single-4090 bounded ED preflight."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from lc_rec.beauty_history_attention.prediction_store import CONDITIONS, PREDICTIONS, read_json, verify_final, write_json


def events(path):
    values = []
    with path.open() as stream:
        for line in stream:
            if not line.startswith("{"):
                continue
            value = json.loads(line)
            if "event" in value:
                values.append(value)
    if not values:
        raise ValueError(f"no ED events in {path}")
    return values


def prediction_cost(generation, lengths, warmups):
    report = verify_final(generation)
    budgets = {}
    for mode in CONDITIONS:
        by_length = defaultdict(list)
        byte_by_length = defaultdict(list)
        with (generation / "final" / mode / PREDICTIONS).open() as stream:
            for row in map(json.loads, stream):
                n = row["input_nonpadding_tokens"]
                if mode != "normal" or row["row_idx"] not in warmups:
                    by_length[n].append(row["generation_seconds"])
                row.pop("beam", None)
                size = len((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
                byte_by_length[n].append(size)
        if len(by_length) < 2 or not by_length.keys() <= lengths.keys():
            raise ValueError(f"insufficient or out-of-axis timing for {mode}")
        # All formal lengths carry their original frequency. When a length is
        # absent from the bounded sample, use the nearest sampled length.
        def estimate(storage, percentile=False):
            buckets = byte_by_length if storage else by_length
            aggregate = max if percentile else statistics.mean
            return sum(count * aggregate(buckets[min(buckets, key=lambda x: (abs(x-n), x))])
                       for n, count in lengths.items())
        budgets[mode] = dict(inference_seconds=estimate(False), candidate_jsonl_bytes=math.ceil(estimate(True)),
                             timed_source_lengths={str(k): v for k, v in sorted(by_length.items())},
                             nearest_bucket_upper_seconds=estimate(False, percentile=True))
    return budgets, report["resource"]


def identity(path):
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def gib(value):
    return math.ceil(value / 2**30) * 2**30


def plan(args):
    audit = read_json(args.cpu_audit)
    test_users = audit["testing"]["users"]
    valid_batches = audit["validation"]["batches"]
    total_batches = sum(epoch["rows"] // 8 for epoch in audit["training"])
    lengths = {int(k): v for k, v in audit["testing"]["source_length"].items()}
    if sum(lengths.values()) != test_users or len(audit["training"]) != 4:
        raise ValueError("incomplete full CPU data")
    train_logs = [events(path) for path in args.train_log]
    per_batch = {}
    per_validation = {}
    timings_load, timings_save, checkpoints, memories = [], [], [], []
    for log in train_logs:
        first = next(x["cursor"] for x in log if x["event"] == "microbatch")
        for x in log:
            kind = x["event"]
            if kind == "microbatch" and x["cursor"] != first:
                per_batch.setdefault(x["cursor"], x["seconds"])
            elif kind == "selection":
                v = x["validation"]
                per_validation.setdefault(v["epoch"], v["seconds"] / v["batches"])
                timings_save.append(x["seconds"])
                memories.append(v["memory"])
            elif kind == "checkpoint":
                timings_save.append(x["seconds"])
                checkpoints.append(x["bytes"])
                memories.append(x["memory"])
            elif kind == "loaded":
                timings_load.append(x["seconds"])
                memories.append(x["memory"])
            elif kind in ("restored", "checkpoint_mode"):
                if kind == "restored":
                    timings_load.append(x["seconds"])
                if "memory" in x:
                    memories.append(x["memory"])
    complete = read_json(args.training / "complete.json")
    for v in complete["evaluations"]:
        per_validation.setdefault(v["epoch"], v["seconds"] / v["batches"])
        memories.append(v["memory"])
    if len(train_logs) < 2 or len(per_batch) < 10 or len(per_validation) < 2:
        raise ValueError("missing bounded two-process train/validation timings")
    counts = defaultdict(list)
    for cursor, seconds in per_batch.items():
        counts[cursor % 8 == 0].append(seconds)
    def avg(batch_aggregate):
        return (7*batch_aggregate(counts[False]) + batch_aggregate(counts[True]))/8
    def p90(samples):
        return statistics.quantiles(samples, n=10, method="inclusive")[-1] if len(samples) > 1 else samples[0]
    train_s = total_batches * avg(statistics.mean)
    train_upper = total_batches * avg(p90)
    validation_s = valid_batches * 4 * statistics.mean(per_validation.values())
    validation_upper = valid_batches * 4 * max(per_validation.values())
    # In the observed bounded process there are two load calls and one restore.
    # Carry the combined setup overhead in budget even for a clean formal run.
    setup_s, save_s = math.fsum(timings_load), 4 * 2 * max(timings_save)
    predictions, generation_memory = prediction_cost(args.generation, lengths, set(args.generation_warmup_users))
    generation_core = sum(x["inference_seconds"] for x in predictions.values())
    generation_upper = sum(x["nearest_bucket_upper_seconds"] for x in predictions.values())
    generation_gen = read_json(args.generation / "final" / "generation.json")
    incomplete = args.failed_generation_receipt is not None
    if incomplete:
        receipt = read_json(args.failed_generation_receipt)
        if (receipt["generation_status"] != "FAILED" or receipt["original_final_exists"] or
                generation_gen["original_generation_status"] != "FAILED" or
                receipt["scored_users"] != generation_gen["assigned_users"]):
            raise ValueError("invalid candidate-only generation disposition")
    warm_store = [read_json(path) for path in sorted((args.generation / "attempts").glob("*/attempt.json"))]
    observed_stage_wall = (sum(receipt["stage_wall_seconds"]) if incomplete else
                           sum(x["load_and_run_seconds"] for x in warm_store))
    overhead = max(0., observed_stage_wall -
                   sum(entry["seconds"] for chunk in generation_gen["timings"] for entry in chunk.values()))
    generation_memory_log = [record["memory"] for path in args.generation_log for record in events(path)
                             if record["event"] == "chunk" and "memory" in record]
    # Runtime overhead includes two loads, chunk I/O and the bounded technical
    # score/visibility probes. Apply observed elapsed residue as an additive term.
    predict_bytes = sum(x["candidate_jsonl_bytes"] for x in predictions.values())
    cpu = read_json(args.metrics)
    pairing = read_json(args.comparison_fixture)
    if cpu["status"] != "PASS" or cpu["scope"] != "bounded protocol only" or pairing["users"] != test_users:
        raise ValueError("unexpected preflight metric/comparison source dimensions")
    stage_timings = cpu["timings"]
    scale = test_users / cpu["users_per_condition"]
    metrics_s = (stage_timings["frozen_asset_load_seconds"] + scale *
                 (stage_timings["storage_integrity_seconds"] + stage_timings["raw_candidate_audit_and_metric_compute_seconds"] +
                  stage_timings["csv_npz_write_seconds"]) + pairing["elapsed_seconds"])
    selected = (args.training / complete["selected_file"]).stat().st_size
    checkpoint = max(checkpoints)
    used = 2*checkpoint + 4*selected + 2*predict_bytes
    disk = gib(1.2*used + checkpoint + selected)
    result = dict(
        formal_budget_ready=not incomplete,
        disposition=("planning estimates from raw candidates; GPU cache/beam acceptance FAILED"
                     if incomplete else "single-4090 capacity extrapolation from completed preflight"),
        assumptions=["one exclusive 24 GiB GPU at observed clocks and current pinned environment",
                     "actual preflight uses training prefixes; full training length/time distribution is not benchmarked",
                     "beam generation length buckets use the nearest timed length when an exact length was not observed",
                     "validation retains four full 8-row-microbatch epoch evaluations",
                     "CPU read/scoring/write scales with users, frozen asset load and full-axis bootstrap stay fixed",
                     "training cap uses the observed empirical p90 per accumulation phase and a 25% overhead allowance",
                     "generation cap uses the largest observed per-length bucket cost and a 25% overhead allowance"],
        corpus=dict(train_microbatches=total_batches, updates=total_batches // 8, validation_batches_per_epoch=valid_batches,
                    generated_users_per_condition=test_users, condition_count=len(CONDITIONS), source_lengths=lengths),
        measured=dict(training_seconds_per_cursor=per_batch, validation_seconds_per_batch=per_validation,
                      reload_seconds=timings_load, selection_and_checkpoint_seconds=timings_save,
                      generation_reported_memory=generation_memory, generation_chunk_memory=generation_memory_log,
                      generation_stage_wall_seconds=observed_stage_wall, training_and_validation_memory=memories,
                      cpu_stage_seconds=stage_timings, full_user_bootstrap_fixture_seconds=pairing["elapsed_seconds"],
                      max_logical_checkpoint_bytes=checkpoint, selected_weights_bytes=selected),
        estimate_seconds=dict(train=train_s, validation_all_epochs=validation_s, load=setup_s, serialization=save_s,
                              generation_core=generation_core, generation_extra=overhead, cpu_metrics_and_pairing=metrics_s,
                              gpu_device_time=train_s+validation_s+setup_s+save_s+generation_core+overhead),
        generation_conditions=predictions,
        disk=dict(estimated_intermediate_bytes=used, formal_prediction_bytes_without_debug_fields=predict_bytes,
                  minimum_free_bytes=disk,
                  basis="two concurrent latest checkpoint files + four selected-state candidates + two prediction copies, "
                        "plus one extra aborted checkpoint and selected write, then round to GiB with 20% reserve"),
        inputs=[identity(path) for path in (*args.train_log, *args.generation_log, args.cpu_audit, args.metrics,
                                            args.comparison_fixture, args.training/"complete.json",
                                            args.generation/"final/completion.json")],
    )
    train_limit = math.ceil(1.25*(train_upper+validation_upper+setup_s+save_s))
    generation_limit = math.ceil(1.25*(generation_upper+overhead))
    metrics_limit = math.ceil(1.5*metrics_s)
    if incomplete:
        result["inputs"].append(identity(args.failed_generation_receipt))
    envelope = "planning_envelope_only" if incomplete else "suggested_hard_limits"
    result[envelope] = dict(train_seconds=train_limit, generation_seconds=generation_limit,
                                            metrics_seconds=metrics_limit, minimum_free_bytes=disk,
                                            chain_seconds=train_limit+generation_limit+metrics_limit)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-audit", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--train-log", type=Path, nargs="+", required=True)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--generation-warmup-users", type=int, nargs="*", default=[])
    parser.add_argument("--generation-log", type=Path, nargs="*", default=[])
    parser.add_argument("--failed-generation-receipt", type=Path)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--comparison-fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = plan(args)
    write_json(args.output, report | {"argv": [sys.executable, *sys.argv]})
    print(json.dumps(report.get("suggested_hard_limits", report.get("planning_envelope_only"))))


if __name__ == "__main__":
    main()
