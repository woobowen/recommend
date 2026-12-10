"""Recompute scenario ETAs from the historical cell matrix and optional live evidence."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo


FRAMES = ("ed", "causal-ed", "decoder")
METHODS = ("PU", "QU", "Beam-QU", "Beam-PU", "PF", "QF", "PLU", "QLU")
DATASETS = ("beauty", "instruments", "toys")
CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")
PU = "llama-letter-instruments-a0-42-pu"
TEST_ROWS = 24772 * 5


def stamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("Times must include their UTC offset")
    return parsed


def times(start, hours):
    if start is None or hours is None:
        return None
    target = start + timedelta(hours=hours)
    return {zone: target.astimezone(ZoneInfo(zone)).isoformat(timespec="minutes")
            for zone in ("America/New_York", "Asia/Shanghai")}


def timing(start, hours):
    return {"remaining_hours": round(hours, 3), "completion": times(start, hours)}


def historic(matrix):
    with matrix.open(newline="") as stream:
        indexed = {(row["unit"], row["method"]): row for row in csv.DictReader(stream)}
    order = [(f"grid-{dataset}-{frame}-42", method) for frame in FRAMES
             for method in METHODS for dataset in DATASETS]
    cells = {f"{unit}-{method.lower()}": indexed[unit, method] for unit, method in order}
    cells[PU] = indexed["llama-letter-instruments-a0-42", "PU"]
    assert len(cells) == 73 and all(r["status"] == "VERIFIED_PREPROBE" and r["seed"] == "42"
                                   for r in cells.values())
    return cells


def updates(paths, cells, observations):
    durations = {}

    def append(name, records):
        if any(record.get("phase") not in {"formal", "formal_train"} for record in records):
            raise ValueError(f"Not a formal update stream for {name}")
        if records:
            durations.setdefault(name, []).extend((row["step"], row["wall_sec"]) for row in records)

    for path in paths:
        name = next((part for part in path.parts if part in cells), None)
        if name is None:
            raise ValueError(f"No known formal experiment ID in {path}")
        records = [json.loads(line) for line in path.read_text().splitlines(keepends=True)
                   if line.endswith("\n")]
        append(name, records)
    for sample in observations:
        for name, worker in sample.get("worker_evidence", {}).items():
            if name not in cells:
                raise ValueError(f"Unrecognized experimental identity {name}")
            for source in worker.get("logs", ()):
                if Path(source["file"]).name == "updates.jsonl":
                    append(name, [json.loads(line) for line in source["raw_complete_lines"]])
    measured = {}
    for name, history in durations.items():
        latest = max(step for step, _ in history)
        eligible = {step: seconds for step, seconds in history if 2 < step and latest - step < 50}
        measured[name] = {"latest_step": latest, "steady_update_samples": len(eligible),
                          "median_seconds": statistics.median(eligible.values()) if eligible else None}
    return measured


def observation(path):
    lines = path.read_text().splitlines()
    at = stamp(lines[0])
    counts = {Path(line.split(maxsplit=1)[1]).parent.name: int(line.split(maxsplit=1)[0])
              for line in lines if line.endswith("/predictions.jsonl")}
    elapsed = next((int(fields[2]) for line in lines for fields in (line.split(),)
                    if len(fields) >= 5 and fields[0] == "4022370" and fields[2].isdigit()), None)
    if not counts or not set(counts) <= set(CONDITIONS) or max(counts.values()) > 24772:
        raise ValueError(f"Invalid E evaluation row counts in {path}")
    return {"source": str(path), "at": at.isoformat(), "counts": counts,
            "predictions": sum(counts.values()), "evaluator_elapsed_seconds": elapsed}


def e_prior(paths, live):
    snapshots = [observation(path) for path in paths]
    for sample in live:
        if sample.get("e_original"):
            scopes = sample["e_original"]["conditions"]
            counts = {name: scopes[name]["rows_from_contiguous_index"] for name in CONDITIONS}
            snapshots.append({"source": "formal_observe embedded E raw tail",
                              "at": sample["started_capture_at"], "counts": counts,
                              "predictions": sum(counts.values()), "evaluator_elapsed_seconds": None})
    snapshots.sort(key=lambda row: stamp(row["at"]))
    if not snapshots:
        return None
    latest = snapshots[-1]
    at = stamp(latest["at"])
    difference = ((at - stamp(snapshots[0]["at"])).total_seconds() if len(snapshots) > 1 else 0)
    count_difference = latest["predictions"] - snapshots[0]["predictions"]
    recent = count_difference / difference if difference > 0 and count_difference > 0 else None
    elapsed = latest["evaluator_elapsed_seconds"]
    anchored = next((sample for sample in reversed(snapshots) if sample["evaluator_elapsed_seconds"]), None)
    cumulative = latest["predictions"] / elapsed if elapsed else (
        anchored["predictions"] / anchored["evaluator_elapsed_seconds"] if anchored else None)
    credible = [x for x in (recent, cumulative) if x is not None and x > 0]
    if not credible:
        return {"snapshots": snapshots, "forecast_rows_per_second": None,
                "E_remaining_evaluation": None, "full_five_conditions_hours_at_rate": None}
    rate = statistics.mean(credible)
    expected = (TEST_ROWS - latest["predictions"]) / rate / 3600
    return {"snapshots": snapshots, "recent_rows_per_second": recent,
            "cumulative_rows_per_second": cumulative, "forecast_rows_per_second": rate,
            "full_five_conditions_hours_at_rate": TEST_ROWS / rate / 3600,
            "E_remaining_evaluation": timing(at, expected)}


def grid_phases(row, option, factor):
    total = [float(row[f"formal_wall_hour_{side}"]) for side in ("low", "high")]
    evaluate = [float(row[f"formal_five_once_hour_{side}"]) for side in ("low", "high")]
    training = [both - best for both, best in zip(total, evaluate)]
    if option == "fast":
        return training[0] * factor, evaluate[0] * factor, 0.0
    if option == "slow":
        return training[1] * factor, evaluate[1] * factor, evaluate[1] * factor
    test = statistics.mean(evaluate) * factor
    return statistics.mean(training) * factor, test, test * 5 / 6


def grid_run(cells, state, live, measured, slots, option, start, later_slots=None, after=0):
    known_ratios = [item["median_seconds"] / float(cells[name]["step2_wall_s"])
                    for name, item in measured.items() if name != PU and item["steady_update_samples"] >= 5]
    factor = (statistics.median(known_ratios) if known_ratios else
              {"fast": 1.0, "central": 1.08, "slow": 1.16}[option])
    active = sum(state.get(name, {}).get("state") == "ACTIVE" for name in cells if name != PU)
    available = [0.0 for _ in range(max(slots, min(active, 4)))]
    if later_slots is not None:
        available.extend([after] * max(0, later_slots - len(available)))
    barrier = 0.0
    overall_training = 0.0
    outcomes = {}
    for frame in FRAMES:
        names = [name for name, row in cells.items() if row["framework"] == frame]
        # Existing in-flight entries start from their live remaining work, then the immutable queue order.
        names.sort(key=lambda name: state.get(name, {}).get("state") != "ACTIVE")
        frame_end = barrier
        for name in names:
            status = state.get(name, {}).get("state")
            if status == "COMPLETE":
                continue
            if status == "FAILED":
                return {"stopped_at_framework": frame, "blocked_on_unrecovered_experiment": name,
                        "earlier_frameworks": outcomes}
            progress = live.get(name, {}).get("progress", {})
            step = max(progress.get("step", 0), measured.get(name, {}).get("latest_step", 0))
            train, best, extra = grid_phases(cells[name], option, factor)
            train *= max(0, 600 - step) / 600
            if progress.get("phase") == "evaluation":
                remaining = (5 - CONDITIONS.index(progress["condition"])) / 5
                if progress["selection"] == "last":
                    best, extra = 0.0, (best * remaining)
                else:
                    best *= remaining
                    if progress["checkpoint"] == 600:
                        extra = 0.0
            index = min(range(len(available)), key=lambda i: available[i])
            begin = max(available[index], barrier)
            overall_training = max(overall_training, begin + train)
            available[index] = begin + train + best + extra
            frame_end = max(frame_end, available[index])
        barrier = frame_end
        outcomes[frame] = timing(start, frame_end)
    return {"frameworks_all_train_eval_and_checks": outcomes,
            "all_grid_training": timing(start, overall_training), "grid_ready_for_review": timing(start, barrier),
            "throughput_factor": factor, "actual_grid_ratio_sampled_cells": len(known_ratios)}


def pu_run(row, state, measured, prior, as_of, conditional_start):
    entry = state.get(PU, {})
    phase = entry.get("state", "PENDING")
    elapsed_updates = measured.get(PU, {}).get("latest_step", 0)
    actual = measured.get(PU, {})
    actual_seconds = actual.get("median_seconds") if actual.get("steady_update_samples", 0) >= 3 else None
    midpoint = actual_seconds or float(row["step2_wall_s"])
    validation_low = float(row["formal_valid_once_hour_low"])
    validation_high = float(row["formal_valid_once_hour_high"])
    test_low = float(row["formal_five_once_hour_low"])
    test_high = float(row["formal_five_once_hour_high"])
    test_center = (prior or {}).get("full_five_conditions_hours_at_rate") or statistics.mean([test_low, test_high])
    if phase in {"COMPLETE", "FAILED"}:
        return {"state": phase, "observed_optimizer_updates": elapsed_updates,
                "technical_completion": entry.get("attempts", [{}])[-1].get("ended_at") if phase == "COMPLETE" else None}
    durations = {}
    for label, speed, valid, test in (("fast", midpoint * .9, validation_low, test_low),
                                       ("central", midpoint, statistics.mean([validation_low, validation_high]), test_center),
                                       ("slow", midpoint * 1.24, validation_high, test_high)):
        # Historic B0/reload and checkpoint I/O is reflected per fresh segment and per native condition.
        train_boundary = (float(row["b0_load_s"]) + float(row["save_s"]) + float(row["resume_s"])) / 3600
        eval_load = 5 * float(row["native_eval_load_s"]) / 3600
        group_remaining = max(0, 6 - elapsed_updates // 64)
        train_h = (384 - elapsed_updates) * speed / 3600 + group_remaining * train_boundary
        primary = as_of if phase == "ACTIVE" else conditional_start
        first = (64 - elapsed_updates) * speed / 3600 + train_boundary + valid if elapsed_updates < 64 else 0.0
        until_last_update = train_h + max(0, group_remaining - 1) * valid
        until_best = until_last_update + valid if group_remaining else 0.0
        durations[label] = {
            "seconds_per_update": round(speed, 3), "first_normal_validation": timing(primary, first),
            "384_optimizer_updates": timing(primary, until_last_update), "six_validations_and_best": timing(primary, until_best),
            "five_condition_evaluation_duration_hours": round(test + eval_load, 3),
            "pu_ready_for_review": timing(primary, until_best + test + eval_load),
        }
    return {"state": phase, "observed_optimizer_updates": elapsed_updates,
            "step_rate_source": "formal" if actual_seconds else "historical bounded PU preprobe",
            "historical_five_conditions_hours": [test_low, test_high],
            "historical_whole_experiment_hours": [float(row[f"formal_wall_hour_{side}"]) for side in ("low", "high")],
            "scenarios": durations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--updates", type=Path, action="append", default=[])
    parser.add_argument("--observation", type=Path, action="append", default=[])
    parser.add_argument("--e-snapshot", type=Path, action="append", default=[])
    parser.add_argument("--as-of", type=stamp)
    parser.add_argument("--grid-start", type=stamp, help="Conditional GRID start if no active formal GRID")
    parser.add_argument("--pu-start", type=stamp, help="Conditional PU launch after external release")
    parser.add_argument("--additional-grid-after", type=float, default=12.0,
                        help="Scenario hours after baseline start at which capacity rises from 2 to 3")
    args = parser.parse_args()
    cells = historic(args.matrix)
    latest = sorted((json.loads(path.read_text()) for path in args.observation),
                    key=lambda sample: stamp(sample["started_capture_at"]))
    queue = json.loads(args.queue.read_text()) if args.queue else ((latest[-1].get("queue") or {}) if latest else {})
    as_of = args.as_of or (stamp(latest[-1]["started_capture_at"]) if latest else datetime.now(timezone.utc))
    state = queue.get("jobs", {})
    live = queue.get("resources", {}).get("workers", {})
    measured = updates(args.updates, cells, latest)
    e = e_prior(args.e_snapshot, latest)
    first_active = any(item.get("state") == "ACTIVE" and name != PU for name, item in state.items())
    start = as_of if first_active else args.grid_start
    scenarios = {"four_slots": (4, None, 0), "two_slots": (2, None, 0),
                 "two_then_three": (2, 3, args.additional_grid_after)}
    result = {
        "as_of": as_of.isoformat(), "historical_matrix": str(args.matrix),
        "formal_new_update_sources": [str(path) for path in args.updates],
        "formal_observation_sources": [str(path) for path in args.observation],
        "actual_new_speed_data": measured, "E_same_BF16_evaluator_prior": e,
        "assumptions": ["Hours start only after resources pass formal admission.",
                        "GRID scenarios range from best=last in every cell to distinct last everywhere; central amortizes 5/6 as an assumption.",
                        "The three GRID frameworks are strict barriers. Individual GRID assignment remains FIFO.",
                        "Live update samples may update the throughput factor. Partially emitted conditions are budgeted in whole-condition fractions.",
                        "The PU projection uses historical PU gradient-update timing and measured E same-evaluator throughput when available. GPU0 external release stays unknown.",
                        "Technical completion times exclude manual scientific review."],
        "GRID": {label: {option: grid_run(cells, state, live, measured, count, option, start, later, after)
                         for option in ("fast", "central", "slow")}
                 for label, (count, later, after) in scenarios.items()},
        "PU": pu_run(cells[PU], state, measured, e, as_of, args.pu_start),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
