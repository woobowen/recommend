"""Estimate completion from IPA formal_observe snapshots and historical timings."""
import argparse
import csv
from datetime import datetime, timezone
import heapq
import json
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo


CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")
FRAMEWORKS = ("ed", "causal-ed", "decoder")
TERMINAL_FAILURES = {"BLOCKED", "FAILED"}
GPU_IDS = ("GPU-dfff0e95-1db6-e2f4-3431-55bb852fa0ae", "GPU-59cac3bd-3645-668b-79c8-839e0d878893")
SCENARIOS = {
    "faster": {"llama_train": 0.94, "llama_eval": 0.94, "llama_overhead": 0.75,
               "grid_slots": 4, "grid_rate": 0.90},
    "center": {"llama_train": 1.0, "llama_eval": 1.0, "llama_overhead": 1.0,
               "grid_slots": 3, "grid_rate": 1.0},
    "slower": {"llama_train": 1.12, "llama_eval": 1.22, "llama_overhead": 1.45,
               "grid_slots": 2, "grid_rate": 1.15},
}


def load(path):
    return json.loads(path.read_bytes())


def epoch(timestamp):
    return datetime.fromisoformat(timestamp).timestamp()


def times(seconds):
    if seconds is None:
        return None
    utc = datetime.fromtimestamp(seconds, timezone.utc)
    return {
        "utc": utc.isoformat(timespec="seconds"),
        "new_york": utc.astimezone(ZoneInfo("America/New_York")).isoformat(timespec="seconds"),
        "beijing": utc.astimezone(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
    }


def logs_of_updates(evidence):
    return [json.loads(line) for record in evidence.get("logs", []) if record["file"].endswith("/updates.jsonl")
            for line in record["raw_complete_lines"]]


def stage_paths(evidences):
    stages = {}
    for evidence in evidences:
        pipeline = evidence["metadata"].get("pipeline.json", {})
        for name, record in pipeline.get("stages", {}).items():
            if name.startswith("validation-"):
                stages[record["request"]["step"]] = record
        for row in evidence.get("validation", []):
            record = row["contents"]
            if record is not None:
                step = record["request"]["step"] if "request" in record else record["step"]
                stages[step] = record
    return stages


def latest_evidences(snapshot_objects, name):
    return [obj["worker_evidence"][name] for obj in snapshot_objects if name in obj["worker_evidence"]]


def recent_updates(evidence, count):
    records = {row["step"]: row for row in logs_of_updates(evidence)}
    return [records[key] for key in sorted(records)[-count:]]


def condition_progress(evidence, condition):
    for name, record in evidence.get("prediction_progress", {}).items():
        if record and (name == condition or f"/{condition}/" in name):
            if isinstance(record, int):
                return record
            for field in ("users_from_row_index", "rows_from_contiguous_index", "complete_rows", "users"):
                if record.get(field) is not None:
                    return record[field]
            lines = record.get("raw_complete_lines", record.get("lines", []))
            if lines:
                return json.loads(lines[-1])["row_idx"] + 1
    return None


def llama_specs(jobs, observations, statuses, probe, priors, e_eval, cutoff):
    rows = {}
    for job in jobs:
        name, method = job["id"], job["method"]
        status = statuses.get(name, {"state": "PENDING", "attempts": []})
        row = rows[method] = {"state": status["state"], "gpu": status.get("gpu"),
                              "observed_update_steps": [], "validation_steps": [], "test_completed": [],
                              "train_updates_done": 0, "generation_seconds_remaining_estimate": sum(e_eval.values())}
        if not status["attempts"]:
            continue
        evidences = latest_evidences(observations, name)
        if not evidences:
            raise ValueError(f"Missing worker evidence for {name}")
        current = evidences[-1]
        metadata = current["metadata"]
        result = metadata.get("result.json", {})
        state = metadata.get("status.json", {})
        row["phase"] = state.get("phase", state.get("status"))
        updates = recent_updates(current, 20)
        if not updates:
            updates = recent_updates(evidences[0], 20)
        validation = stage_paths(evidences)
        row["validation_steps"] = sorted(validation)
        row["observed_update_steps"] = [r["step"] for r in updates]
        row["observed_update_seconds"] = [r["wall_sec"] for r in updates]
        committed = [entry["checkpoint"]["step"] for snap in evidences
                     for name, entry in snap["metadata"].get("pipeline.json", {}).get("stages", {}).items()
                     if name.startswith("train-")]
        completed = max([*row["observed_update_steps"], *row["validation_steps"], *committed], default=0)
        if status["state"] == "COMPLETE" or state.get("phase") == "evaluation":
            completed = 384
        completed = max(completed, metadata.get("resume.json", {}).get("last_committed_step", 0))
        row["train_updates_done"] = completed
        final_checkpoints = [record["mtime"] for ev in evidences for record in ev.get("checkpoint_stat", [])
                             if record["path"].endswith("/train-000384/last.pt")]
        row["actual_final_training_checkpoint"] = times(max(final_checkpoints)) if final_checkpoints else None
        row["test_completed"] = list(result.get("test", {}))
        for stage_name, receipt in metadata.get("pipeline.json", {}).get("stages", {}).items():
            if stage_name.startswith("evaluation-"):
                condition = receipt["request"]["condition"]
                if condition not in row["test_completed"]:
                    row["test_completed"].append(condition)
        active_condition = state.get("condition") if state.get("phase") == "evaluation" else None
        row["active_condition"] = active_condition
        if active_condition is not None:
            row["test_completed"] = list(CONDITIONS[:CONDITIONS.index(active_condition)])
            current_users = condition_progress(current, active_condition)
            row["active_condition_users"] = current_users
            if current_users is not None:
                row["current_condition_fraction"] = min(1, current_users / job["test_users"])
            elif state.get("started_unix") is not None:
                elapsed = max(0, cutoff - state["started_unix"] - float(probe[method]["native_eval_load_s"]))
                row["current_condition_fraction"] = min(0.95, elapsed / e_eval[active_condition])
            else:
                row["current_condition_fraction"] = 0.0
        condition_seconds = dict(e_eval)
        if active_condition is not None:
            prediction_samples = []
            for snap in observations:
                evidence = snap["worker_evidence"].get(name, {})
                phase = evidence.get("metadata", {}).get("status.json", {})
                users = condition_progress(evidence, active_condition)
                if (phase.get("token") == state["token"] and users is not None):
                    prediction_samples.append((epoch(snap["started_capture_at"]), users))
            if len(prediction_samples) >= 2:
                start_time, start_users = prediction_samples[0]
                last_time, last_users = prediction_samples[-1]
                if last_time - start_time >= 300 and last_users > start_users:
                    pace = (last_time - start_time) / (last_users - start_users)
                    row["active_prediction_pace"] = {
                        "seconds_per_user": pace, "users_added": last_users - start_users,
                        "seconds_measured": last_time - start_time, "condition": active_condition,
                        "samples": [{"time": times(at), "users": count} for at, count in prediction_samples],
                    }
                    # Keep the measured concurrent phase in the forecast and
                    # allow for the expected release of the remaining GRID.
                    condition_seconds[active_condition] = (
                        e_eval[active_condition] + pace * job["test_users"]
                    ) / 2
        row["generation_seconds_remaining_estimate"] = sum(
            condition_seconds[c] * (1 - (row.get("current_condition_fraction", 0.0) if c == active_condition else 0))
            for c in CONDITIONS if c not in row["test_completed"])
        if status["state"] == "COMPLETE":
            row["completed_at"] = times(epoch(status["attempts"][-1]["ended_at"]))
            row["generation_seconds_remaining_estimate"] = 0.0

    measured_ratios = [median(row["observed_update_seconds"]) / float(probe[method]["step2_wall_s"])
                       for method, row in rows.items() if row.get("observed_update_seconds")]
    scale = median(measured_ratios) if measured_ratios else 1.0
    mixed = {"QU": 249.642, "Beam-QU": 235.322}
    for method, row in rows.items():
        measured = row.get("observed_update_seconds", [])
        if measured:
            row["seconds_per_update"] = median(measured)
            row["training_rate_source"] = "recent formal update records"
        elif method in mixed:
            row["seconds_per_update"] = mixed[method]
            row["training_rate_source"] = "historical two-GRID mixed benchmark"
        else:
            row["seconds_per_update"] = float(probe[method]["step2_wall_s"]) * scale
            row["training_rate_source"] = "historical per-method update scaled to formal observations"
        row["future_validation_count"] = max(0, 6 - len(row["validation_steps"]))
        if row.get("active_condition") or row["state"] == "COMPLETE":
            row["future_validation_count"] = 0
        remaining_conditions = max(0, len(CONDITIONS) - len(row["test_completed"]))
        active_load = int(row.get("active_condition") is not None and row.get("current_condition_fraction", 0) > 0)
        pause = priors["validation_admission_seconds_proxy"]
        eval_load = float(probe[method]["native_eval_load_s"])
        next_train_starts = max(0, (383 - row["train_updates_done"]) // 64 + 1)
        if row.get("phase") == "train" and row["state"] == "ACTIVE":
            next_train_starts = max(0, next_train_starts - 1)
        saving = float(probe[method]["save_s"])
        row["seconds_training_overhead"] = next_train_starts * (
            float(probe[method]["b0_load_s"]) + float(probe[method]["resume_s"]) + saving
        )
        row["seconds_validation"] = row["future_validation_count"] * priors["sixth_validation_evidence_seconds_proxy"]
        row["seconds_validation_overhead"] = row["future_validation_count"] * (pause + eval_load)
        row["seconds_eval_overhead"] = max(0, remaining_conditions - active_load) * (eval_load + pause)
    return rows


def schedule_llama(rows, cutoff, scenario, queue):
    available = {gpu: cutoff for gpu in GPU_IDS}
    schedule = {}
    unresolved = []
    # Active reservations have a real physical owner; pending claims follow priority.
    queue_order = [(method, row) for method, row in rows.items() if row["state"] in {"ACTIVE", "CLAIMED"}]
    queue_order.extend((method, row) for method, row in rows.items() if row["state"] not in {"ACTIVE", "CLAIMED"})
    for method, row in queue_order:
        if row["state"] in TERMINAL_FAILURES:
            unresolved.append(method)
            continue
        if row["state"] == "COMPLETE":
            schedule[method] = {"technical_ready_actual": row["completed_at"]}
            continue
        gpu = row["gpu"] if row["state"] in {"ACTIVE", "CLAIMED", "RETRY"} and row["gpu"] in available else min(
            available, key=available.get)
        start = available[gpu]
        train = (384 - row["train_updates_done"]) * row["seconds_per_update"] * scenario["llama_train"]
        train_overhead = row["seconds_training_overhead"] * scenario["llama_overhead"]
        val = row["seconds_validation"] * scenario["llama_eval"]
        val_overhead = row["seconds_validation_overhead"] * scenario["llama_overhead"]
        final_validation = (val + val_overhead) / row["future_validation_count"] if row["future_validation_count"] else 0
        trained = start + train + train_overhead + val + val_overhead - final_validation
        testing = trained + final_validation
        evaluation = row["generation_seconds_remaining_estimate"] * scenario["llama_eval"]
        evaluation += row["seconds_eval_overhead"] * scenario["llama_overhead"]
        end = testing + evaluation
        available[gpu] = end + 20
        schedule[method] = {
            "gpu": gpu, "remaining_work_start": times(start),
            "updates_complete_estimate": times(trained) if row["train_updates_done"] < 384 else None,
            "last_training_checkpoint_observed": row["actual_final_training_checkpoint"] if "actual_final_training_checkpoint" in row else None,
            "five_condition_evaluation_start_estimate": (times(testing + row["seconds_eval_overhead"]
                                                               * scenario["llama_overhead"] / len(CONDITIONS))
                                                         if not row.get("active_condition") else None),
            "technical_ready": times(end),
        }
    predicted_end = max(available.values()) - 20
    observed_finishes = [epoch(row["completed_at"]["utc"]) for row in rows.values() if row.get("completed_at")]
    stop = max([predicted_end, *observed_finishes])
    if all(row["state"] == "COMPLETE" for row in rows.values()):
        stop = max(observed_finishes)
    return {"methods": schedule, "technical_ready_all": times(stop) if not unresolved else None,
            "technical_ready_schedulable": times(stop), "blocked_or_failed_methods": unresolved,
            "assumed_distinct_gpu_lanes": len(available),
            "gpu_admission_reasons_at_cutoff": queue.get("gpu_admission")}


def live_grid_timing(jobs, observations, queue):
    measured = []
    for job in jobs:
        name = job["id"]
        status = queue["jobs"][name]
        if status["state"] != "COMPLETE" or len(status["attempts"]) != 1:
            continue
        evidences = latest_evidences(observations, name)
        if not evidences:
            continue
        current = evidences[-1]
        inputs = recent_updates(current, 20)
        result = current["metadata"].get("result.json", {})
        progress = current["metadata"].get("progress.json", {})
        final = [entry["mtime"] for entry in current.get("checkpoint_stat", [])
                 if entry["path"].endswith("/step-000600.pt")]
        physical = sum(len(item["conditions"]) for item in result.get("evaluation", {}).values())
        if not physical:
            validations = stage_paths(evidences)
            if set(validations) == set(range(100, 601, 100)):
                best = max(validations.values(), key=lambda rec: (rec["score"], -rec["step"]))
                physical = 5 if best["step"] == 600 else 10
        if not inputs or not final or not physical:
            continue
        # Queue observer polls every 20 s, so its fallback end can be late by
        # one tick when the detailed completed-cell output was intentionally omitted.
        ended = progress["unix"] if progress.get("phase") == "complete" else epoch(status["attempts"][-1]["ended_at"])
        seconds = ended - max(final)
        if seconds <= 0:
            continue
        measured.append({"id": name, "framework": job["framework"], "dataset": job["dataset"],
                         "method": job["method"], "optimizer_seconds": 600 * median(r["wall_sec"] for r in inputs),
                         "test_seconds_from_last_validation_receipt": seconds,
                         "physical_test_conditions": physical,
                         "source": "formal observed update median and last validation checkpoint mtime to complete timestamp"})
    return measured


def grid_specs(jobs, observations, queue, past, cutoff):
    live = live_grid_timing(jobs, observations, queue)
    rates = live + past
    rows = {}
    for job in jobs:
        name, framework, domain, method = (job[k] for k in ("id", "framework", "dataset", "method"))
        status = queue["jobs"][name]
        state = status["state"]
        row = rows[name] = {"framework": framework, "state": state, "priority": job["priority"]}
        if state == "COMPLETE":
            row["completed_at"] = epoch(status["attempts"][-1]["ended_at"])
            continue
        if state in TERMINAL_FAILURES:
            continue
        candidates = []
        for model, kind in ((framework, method), (framework, None), ("causal-ed", method), ("causal-ed", None)):
            candidates = [r for r in rates if r["framework"] == model and r["dataset"] == domain
                          and (kind is None or r["method"] == kind)]
            if candidates:
                break
        if not candidates:
            raise ValueError(f"No matched GRID timing proxy for {name}")
        by_domain = [r for r in past if r["dataset"] == domain and r["framework"] == "causal-ed"]
        val_time = median(v["validation_plus_boundary_overhead_seconds"] / 6 for v in by_domain)
        test = median(r["test_seconds_from_last_validation_receipt"] / r["physical_test_conditions"]
                      for r in candidates)
        step_speed = median(r["optimizer_seconds"] / 600 for r in candidates)
        evidences = latest_evidences(observations, name)
        steps, valid, tests, in_condition = 0, 0, 0, 0.0
        physical = 10
        if evidences:
            current = evidences[-1]
            progress = current["metadata"].get("progress.json", {})
            updates = recent_updates(current, 20)
            if len(updates) >= 5:
                step_speed = median(r["wall_sec"] for r in updates)
            resume = current["metadata"].get("resume.json", {})
            steps = max(progress.get("step", 0), resume.get("step", 0),
                        updates[-1]["step"] if updates else 0)
            validations = stage_paths(evidences)
            valid = len(validations)
            if progress.get("phase") == "evaluation":
                steps, valid = 600, 6
                selection = progress.get("selection")
                condition = progress.get("condition")
                if selection == "best" and progress.get("checkpoint") == 600:
                    physical = 5
                if selection in {"best", "last"} and condition in CONDITIONS:
                    tests = CONDITIONS.index(condition) + (len(CONDITIONS) if selection == "last" else 0)
                    in_condition = min(.95, max(0.0, cutoff - progress["unix"]) / test)
        row.update(optimizer_updates_complete=steps, validations_complete_observed=valid, physical_test_conditions=physical,
                   completed_test_conditions_inferred=tests, seconds_per_optimizer_update=step_speed,
                   seconds_per_native_test_condition=test, evidence_ids=[r["id"] for r in candidates],
                   seconds_validation=val_time * max(0, 6 - valid),
                   seconds_training=max(0, 600 - steps) * step_speed,
                   seconds_test=max(0, physical - tests - in_condition) * test,
                   seconds_other=22.0)
    return rows, live


def schedule_grid(rows, cutoff, scenario):
    finishes = {}
    ready_at = cutoff
    prior_blocked = False
    for framework in FRAMEWORKS:
        cohort = [(name, row) for name, row in rows.items() if row["framework"] == framework]
        if all(row["state"] == "COMPLETE" for _, row in cohort):
            finishes[framework] = {"actual": times(max(row["completed_at"] for _, row in cohort))}
            continue
        slots = [ready_at] * scenario["grid_slots"]
        if prior_blocked:
            finishes[framework] = {"blocked_by_previous_framework": True}
            continue
        failed = [name for name, row in cohort if row["state"] in TERMINAL_FAILURES]
        def duration(item):
            return sum(item[k] for k in ("seconds_validation", "seconds_training", "seconds_test", "seconds_other")) * scenario["grid_rate"]
        active = sorted((duration(row) for _, row in cohort if row["state"] in {"ACTIVE", "CLAIMED"}), reverse=True)
        for index, work in enumerate(active):
            slots[index % len(slots)] += work
        heapq.heapify(slots)
        for _, row in cohort:
            if row["state"] in {"PENDING", "RETRY"}:
                heapq.heapreplace(slots, slots[0] + duration(row))
        ready_at = max(slots)
        prior_blocked |= bool(failed)
        finishes[framework] = {"technical_ready": times(ready_at) if not failed else None,
                               "technical_ready_schedulable": times(ready_at), "failed_or_blocked": failed}
    last = finishes[FRAMEWORKS[-1]]
    return {"frameworks": finishes, "technical_ready_72": last.get("actual", last.get("technical_ready")),
            "effective_grid_slots": scenario["grid_slots"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ipa_directory", type=Path, help="Directory containing formal_matrix.json and published timing evidence")
    parser.add_argument("observations", type=Path, nargs="+", help="Timestamped formal_observe JSON files")
    args = parser.parse_args()
    root = args.ipa_directory
    postrun = root / "formal_evidence/postrun-20261211"
    observations = sorted((load(p) for p in args.observations), key=lambda obj: epoch(obj["started_capture_at"]))
    latest = observations[-1]
    cutoff = epoch(latest["started_capture_at"])
    queue = latest["queue"]
    matrix = load(root / "formal_matrix.json")["jobs"]
    plans = {kind: [j for j in matrix if j["family"] == kind] for kind in ("llama", "grid")}
    with (root / "results/matrix.csv").open(newline="", encoding="utf-8") as stream:
        probe = {r["method"]: r for r in csv.DictReader(stream) if r["route"] == "llama"}
    priors = load(postrun / "eta.json")["pu"]
    e_eval = {c: latest["e_original"]["conditions"][c]["completed_metric"]["seconds"] for c in CONDITIONS}
    llama = llama_specs(plans["llama"], observations, queue["jobs"], probe, priors, e_eval, cutoff)
    grid, grid_live = grid_specs(plans["grid"], observations, queue, load(postrun / "grid-phase-durations.json"), cutoff)
    print(json.dumps({
        "cutoff": times(cutoff), "observations": [o["started_capture_at"] for o in observations],
        "llama_actual_and_rate_inputs": llama, "prior_completed_E_BF16_seconds_by_condition": e_eval,
        "historical_PU_validation_seconds": priors["sixth_validation_evidence_seconds_proxy"],
        "historical_PU_validation_admission_wait_seconds": priors["observed_validation_admission_wait_seconds"],
        "live_grid_timing_proxies": grid_live, "grid_cell_estimate_inputs": grid,
        "llama_eta": {name: schedule_llama(llama, cutoff, scenario, queue) for name, scenario in SCENARIOS.items()},
        "grid_eta": {name: schedule_grid(grid, cutoff, scenario) for name, scenario in SCENARIOS.items()},
        "scenario_parameters": SCENARIOS,
        "assumptions": [
            "Two distinct LLaMA lanes. Existing activity holds its physical lane; the next method takes the first eligible equivalent lane.",
            "Five-condition timing uses same-domain original E BF16 full-test wall seconds (plus launch/admission). Active progress uses observed rows. With at least five minutes of measurable advancement, its active-condition rate equally combines concurrent live throughput and the historical condition to allow for GRID release. Otherwise use the prior or elapsed progress.",
            "GRID scenarios use respectively 4, 3 and 2 effective slots and bounded rate variation to reflect transitions and possible BF16 reductions. The central three-slot model amortizes short drains and one lost slot during sustained BF16.",
            "Untested GRID scopes assume separate best/last unless current selection shows step 600 is best. Pessimistic to the extent of later aliasing.",
            "Sensitivity scenarios assume sustained authorized resource availability and no new failures, and are not statistical confidence intervals.",
            "Technical readiness means native results and validation/selection receipts; research acceptance is outside this estimate.",
        ],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
