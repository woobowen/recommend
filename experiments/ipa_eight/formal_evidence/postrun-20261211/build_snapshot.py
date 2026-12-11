"""Summarize the saved IPA snapshot. Does not evaluate a model or contact the server."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
import heapq
import json
from pathlib import Path
from statistics import median, quantiles
from zoneinfo import ZoneInfo

CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")
FRAMEWORKS = ("ed", "causal-ed", "decoder")
METHODS = ("PU", "QU", "Beam-QU", "Beam-PU", "PF", "QF", "PLU", "QLU")
DATASETS = ("Beauty", "Instruments", "Toys")
NY = ZoneInfo("America/New_York")
BJ = ZoneInfo("Asia/Shanghai")
UTC = timezone.utc


def load(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def lines(path):
    if not path.is_file():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def table(path, records):
    names = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows({
            k: json.dumps(v, ensure_ascii=False, separators=(",", ":")) if isinstance(v, (dict, list)) else v
            for k, v in row.items()
        } for row in records)


def ts(value):
    if isinstance(value, (float, int)):
        return value
    return datetime.fromisoformat(value).timestamp()


def times(value):
    if value is None:
        return {}
    d = datetime.fromtimestamp(ts(value), UTC)
    return {"utc": d.isoformat(), "est": d.astimezone(NY).isoformat(), "beijing": d.astimezone(BJ).isoformat()}


def aliases(result):
    return result.get("evaluation_aliases", {})


def audit_snapshot(raw, out):
    out.mkdir(exist_ok=True, parents=True)
    capture = load(raw / "capture.json")
    files = load(raw / "files.json")
    for name, record in files.items():
        if name == "source/formal-source.tar" and not (raw / name).is_file():
            archive_hash = capture["source_archive_and_runner_hashes"]["stdout"].splitlines()[0].split()[0]
            assert record["sha256"] == archive_hash
            for line in (raw / "source/SOURCE.sha256").read_text().splitlines():
                expected, member = line.split("  ", 1)
                source = raw.parent / "source" / member
                assert sha256(source.read_bytes()).hexdigest() == expected
            continue
        contents = (raw / name).read_bytes()
        assert len(contents) == record["bytes_captured"]
        assert sha256(contents).hexdigest() == record["sha256"]
    queue = load(raw / "queue.json")
    matrix = load(raw / "matrix.json")["jobs"]
    resources = lines(raw / "resources.jsonl")
    events = lines(raw / "events.jsonl")
    assert capture["source_integrity"]["returncode"] == 0
    assert len(matrix) == 73 and set(queue["jobs"]) == {r["id"] for r in matrix}
    assert [(j["framework"], j["method"], j["dataset"]) for j in matrix[:-1]] == [
        (f, m, d) for f in FRAMEWORKS for m in METHODS for d in DATASETS]
    assert all(j["seed"] == 42 for j in matrix)
    assert matrix[-1]["id"] == "llama-letter-instruments-a0-42-pu"
    gpu_indices = {key: val["index"] for key, val in queue["resources"]["gpus"].items()}

    grid, full_metrics, available_metrics, validations, durations = [], [], [], [], []
    for spec in matrix[:-1]:
        name = spec["id"]
        q = queue["jobs"][name]
        state = q["state"]
        attempts = q["attempts"]
        paths = [raw / Path(a["path"]).relative_to(capture["campaign"]) for a in attempts]
        current = attempts[-1] if attempts else {}
        d = paths[-1] if paths else None
        prog = load(d / "progress.json", {}) if d else {}
        result = load(d / "result.json", {}) if d else {}
        val, receipts, updates = {}, {}, {}
        base = {k: spec[k] for k in ("id", "framework", "dataset", "method", "seed", "b0_step")}
        for path in paths:
            for f in sorted(path.glob("validation-*/validation.json")):
                v = load(f)
                val[v["step"]] = (v, f)
            for f in sorted(path.glob("test-*/**/result.json")):
                v = load(f)
                key = (f.parent.parent.name.removeprefix("test-"), v["condition"])
                if key in receipts:
                    assert load(receipts[key]) == v
                receipts[key] = f
            for u in lines(path / "updates.jsonl"):
                assert u["step"] not in updates
                updates[u["step"]] = u
        vals = [entry[0] for _, entry in sorted(val.items())]
        best = max(vals, key=lambda r: (r["score"], -r["step"]), default={})
        should_seen = list(range(1, max(updates, default=0) + 1))
        assert sorted(updates) == should_seen
        assert list(val) == list(range(100, max(val, default=0) + 1, 100))
        stage = prog.get("phase")
        step = max(updates, default=0)
        if state == "ACTIVE":
            assert 0 <= step <= 600
            phase = "VALIDATION_OR_EVALUATION" if stage in ("validation", "evaluation", "complete") else "TRAINING"
        elif state == "COMPLETE":
            phase = "COMPLETE"
            assert step == 600 and len(vals) == 6 and current["exit_code"] == 0
            assert result["status"] == "COMPLETE" and result["steps"] == step and result["windows"] == 9600
            assert result["selection"]["validations"] == vals and result["selection"]["best"] == best
            assert set(aliases(result)) == {"best", "last"}
        else:
            phase = "PENDING" if state == "PENDING" else "FAILED_OR_BLOCKED"
        for item in vals:
            f = val[item["step"]][1]
            metrics = item["metrics"]
            validations.append({
                **base, "current_attempt": q.get("attempt"), "produced_in": f.relative_to(raw).as_posix(),
                "step": item["step"], "selected_best_so_far": item["step"] == best["step"],
                "checkpoint": item["checkpoint"], "predictions": item["predictions"],
                "receipt_sha256": files[f.relative_to(raw).as_posix()]["sha256"],
                "receipt_server_path": files[f.relative_to(raw).as_posix()]["source"],
                "users": metrics["users"], "recall@5_count": round(metrics["recall@5"] * metrics["users"]),
                **metrics,
            })

        def metric_row(kind, physical, condition, receipt):
            met = receipt["metrics"]
            assert met["users"] == spec["test_users"] == receipt["axis"]["users"]
            f = receipts[(physical, condition)]
            assert receipt == load(f)
            return {
                **base, "attempt": q.get("attempt"), "best_step": best.get("step"),
                "checkpoint_selection": kind, "physical_evaluation": physical,
                "checkpoint_step": best.get("step") if kind == "best" else 600,
                "condition": condition, "receipt": f.relative_to(raw).as_posix(),
                "receipt_sha256": files[f.relative_to(raw).as_posix()]["sha256"],
                "receipt_server_path": files[f.relative_to(raw).as_posix()]["source"],
                "checkpoint_sha256": receipt["checkpoint"]["sha256"],
                "checkpoint": receipt["checkpoint"]["path"], "predictions": receipt["predictions"],
                "test_axis": receipt["axis"], **met,
            }

        if state == "COMPLETE":
            for kind, physical in aliases(result).items():
                evaluation = result["evaluation"][physical]
                assert set(evaluation["conditions"]) == set(CONDITIONS)
                expected_step = best["step"] if kind == "best" else 600
                assert evaluation["step"] == expected_step
                for condition in CONDITIONS:
                    receipt = evaluation["conditions"][condition]
                    assert receipt["checkpoint"] == evaluation["checkpoint"]
                    full_metrics.append(metric_row(kind, physical, condition, receipt))
        else:
            for (kind, condition), path in receipts.items():
                available_metrics.append(metric_row(kind, kind, condition, load(path)))

        # Infer phase wall times only from unretried runs. The first update to
        # each receipt uses monotonic intervals and the saved server clock pair.
        if state == "COMPLETE" and len(attempts) == 1:
            reference = next((line for line in resources if line["at"] >= current["started_at"]), None)
            terminal = ts(current["ended_at"])
            optimizer = sum(u["wall_sec"] for u in updates.values())
            vals_t = 0.0
            validation_secs = []
            for s, (v, vf) in sorted(val.items()):
                end_prev = updates[s]["end_monotonic_ns"]
                if s < 600:
                    # Next update starts after validation, checkpoint, and file I/O.
                    seconds = (updates[s + 1]["start_monotonic_ns"] - end_prev) / 1e9
                else:
                    # The validation receipt precedes checkpoint save. The file host
                    # realtime-to-monotonic relation comes from the final observation.
                    seconds = files[vf.relative_to(raw).as_posix()]["mtime_ns"] / 1e9 - end_prev / 1e9 - capture["clock_offset_seconds"]
                assert seconds >= 0 and seconds < 600, (name, s, seconds)
                validation_secs.append(seconds)
                vals_t += seconds
            last_val_time = files[val[600][1].relative_to(raw).as_posix()]["mtime_ns"] / 1e9
            test_receipt_times = {}
            previous = last_val_time
            for file in sorted(receipts.values(), key=lambda f: files[f.relative_to(raw).as_posix()]["mtime_ns"]):
                at = files[file.relative_to(raw).as_posix()]["mtime_ns"] / 1e9
                test_receipt_times[file.relative_to(d).as_posix()] = at - previous
                previous = at
            durations.append({
                **base, "attempt": 1, "wall_seconds": terminal - ts(current["started_at"]),
                "optimizer_seconds": optimizer, "validation_plus_boundary_overhead_seconds": vals_t,
                "validation_phases_including_boundary_overhead_seconds": validation_secs,
                "test_seconds_from_last_validation_receipt": previous - last_val_time,
                "test_condition_segments_seconds": test_receipt_times,
                "test_first_segment_includes_last_checkpoint_and_eval_setup": True,
                "physical_test_conditions": len(receipts),
                "measured_train_median_seconds_per_update": median(u["wall_sec"] for u in updates.values()),
                "launch_to_first_update_prior_resource_snapshot": reference["at"] if reference else None,
            })

        when = {"started": times(attempts[0]["started_at"] if attempts else None),
                "attempt_started": times(current.get("started_at")), "finished": times(current.get("ended_at"))}
        grid.append({
            **base, "priority": spec["priority"], "status": phase, "queue_state": state,
            "worker_phase": stage, "attempt": q.get("attempt"), "train_steps_done": step,
            "train_steps_required": 600, "validations_done": len(vals), "validations_required": 6,
            "validation_steps": [i["step"] for i in vals], "best_step": best.get("step"),
            "best_recall@5": best.get("score"), "evaluation_checkpoint": prog.get("selection"),
            "active_condition": prog.get("condition"),
            "best_test_conditions_done": [c for c in CONDITIONS if (aliases(result).get("best", "best"), c) in receipts],
            "last_test_conditions_done": [c for c in CONDITIONS if (aliases(result).get("last", "last"), c) in receipts],
            "test_conditions_required_per_checkpoint": 5, "gpu": gpu_indices.get(current.get("gpu")),
            "gpu_uuid": current.get("gpu"), "pid": current.get("process", {}).get("pid") if state == "ACTIVE" else None,
            **{f"{label}_{zone}": value.get(zone) for label, value in when.items()
               for zone in ("utc", "est", "beijing")},
            "exit_code": current.get("exit_code"), "queue_reason": q.get("reason", "awaiting_dispatch"),
            "server_result": f"{current['path']}/result.json" if state == "COMPLETE" else None,
            "server_result_sha256": files[(d / "result.json").relative_to(raw).as_posix()]["sha256"] if state == "COMPLETE" else None,
            "effective_config_sha256": files.get((d / "effective.json").relative_to(raw).as_posix(), {}).get("sha256") if d else None,
            "pause_or_failure_attempts": [{k: a.get(k) for k in (
                "path", "started_at", "ended_at", "gpu", "result", "exit_code", "cleanup_needed")}
                for a in attempts[:-1]],
        })

    pu_spec = matrix[-1]
    pu_q = queue["jobs"][pu_spec["id"]]
    pu_attempt = pu_q["attempts"][-1]
    pu_p = raw / Path(pu_attempt["path"]).relative_to(capture["campaign"])
    pu_status = load(pu_p / "status.json")
    pu_update = [u for f in sorted(pu_p.glob("stages/train-*/updates.jsonl")) for u in lines(f)]
    assert [u["step"] for u in pu_update] == list(range(1, len(pu_update) + 1))
    pu_selection = [load(f) for f in sorted(pu_p.glob("selection-*.json"))]
    pu_best = max(pu_selection, key=lambda r: (r["score"], -r["checkpoint"]["step"]))
    assert pu_best["best"] == pu_selection[-1]["best"]
    pu_latest = load(raw / Path(pu_status["stage_dir"]).relative_to(capture["campaign"]) / "worker_progress.json", {})
    pu_val = [{**v, "step": v["checkpoint"]["step"], "hit@5_count": round(
        v["score"] * v["metrics"]["Normal"]["users"])} for v in pu_selection]
    pu_conditions = {}
    for condition in CONDITIONS:
        receipt_path = pu_p / "stages" / f'evaluation-{pu_best["checkpoint"]["step"]:06d}-{condition}' / "receipt.json"
        receipt = load(receipt_path)
        snapshots = capture["live_attempts"].get(pu_p.relative_to(raw).as_posix(), {}).get("test_prediction_progress", {})
        partial = next((v for k, v in snapshots.items() if f"/{condition}/" in k), None)
        pu_conditions[condition] = {
            "users": receipt["metrics"][condition]["users"] if receipt else (partial or {}).get("users_from_row_index", 0),
            "required": pu_spec["test_users"], "committed": receipt is not None, "partial_prediction_progress": partial,
            "native_metrics": receipt["metrics"][condition] if receipt else None,
            "receipt": receipt_path.relative_to(raw).as_posix() if receipt else None,
        }
    pu = {
        "capture": times(capture["capture_started_at"]), "spec": pu_spec,
        "state": pu_q["state"], "attempt": pu_q["attempt"], "queue_reason": pu_q["reason"],
        "gpu": gpu_indices[pu_attempt["gpu"]], "gpu_uuid": pu_attempt["gpu"], "phase": pu_status["phase"],
        "stage_state": pu_status["status"], "worker_progress": pu_latest,
        "coordinator_pid": pu_attempt["process"]["pid"], "active_process_pid": pu_status.get("pid"),
        "started": times(pu_attempt["started_at"]), "finished": times(pu_attempt.get("ended_at")),
        "train_steps_done": len(pu_update), "train_steps_required": pu_spec["optimizer_updates"],
        "train_windows_done": sum(u["windows"] for u in pu_update),
        "committed_validations": pu_val, "validations_done": len(pu_val), "validations_required": 6,
        "best_so_far": pu_best["best"], "best_validation_metrics": pu_best["metrics"]["Normal"],
        "recent_update_wall_seconds": [u["wall_sec"] for u in pu_update[-12:]],
        "recent_median_seconds_per_update": median(u["wall_sec"] for u in pu_update[-12:]),
        "test": pu_conditions, "test_started": pu_status["phase"] == "evaluation" or any(c["users"] for c in pu_conditions.values()),
        "latest_update": pu_update[-1],
    }

    scheduler = analyze_scheduler(capture, queue, grid, resources, events, gpu_indices)
    eta = estimate(capture, grid, durations, pu, resources, raw)
    totals = {f: dict(Counter(row["status"] for row in grid if row["framework"] == f))
              for f in FRAMEWORKS}
    snapshot = {"job_id": queue["job_id"], "execution_commit": queue["commit"], "capture": capture["capture_started_at"],
                "queue_updated_at": queue["updated_at"], "grid_by_framework": totals,
                "grid_counts": dict(Counter(row["status"] for row in grid)), "pu": pu,
                "qu": {"runnable_matrix_rows": 0, "observed_registered_worker": False,
                       "runner_job_names": capture["registered_ipa_jobs"], "request_file_names": capture["existing_ipa_requests"],
                       "qu_named_workers": capture["qu_llama_named_workers"],
                       "gate": "E-LLaMA web GPT second review and explicit user approval",
                       "scope": "Listed original IPA job state, requests, formal matrix and campaign worker paths."}}
    assert len(grid) == 72 and all(len([i for i in grid if i["framework"] == f]) == 24 for f in FRAMEWORKS)
    assert len(full_metrics) == 10 * sum(g["status"] == "COMPLETE" for g in grid)
    save(out / "snapshot.json", snapshot)
    save(out / "grid-status.json", grid)
    table(out / "grid-status.csv", grid)
    save(out / "grid-final-results.json", full_metrics)
    table(out / "grid-final-results.csv", full_metrics)
    save(out / "grid-in-progress-receipts.json", available_metrics)
    table(out / "grid-validation.csv", validations)
    save(out / "grid-phase-durations.json", durations)
    save(out / "scheduler.json", scheduler)
    save(out / "eta.json", eta)


def analyze_scheduler(capture, queue, grid, resources, events, gpu_indices):
    dispatch = [e for e in events if e["event"] == "dispatch" and e["id"].startswith("grid-")]
    exits = [e for e in events if e["event"] == "worker_exit" and e["id"].startswith("grid-")]
    pauses = [e for e in events if e["event"] == "grid_cooperative_pause"]
    names = {row["id"]: row for row in grid}
    first = [e for e in dispatch if e["attempt"] == 1]
    assert [names[e["id"]]["priority"] for e in first] == list(range(1, len(first) + 1))
    assert len({(e["id"], e["attempt"]) for e in dispatch}) == len(dispatch)
    assert all([a["path"] for a in j["attempts"]] == list(dict.fromkeys(a["path"] for a in j["attempts"]))
               for j in queue["jobs"].values())
    assert not [row for row in grid if row["status"] == "COMPLETE" and row["exit_code"]]
    transitions = []
    for old, new in zip(FRAMEWORKS, FRAMEWORKS[1:]):
        previous_exit = [e for e in exits if e["state"] == "COMPLETE" and names[e["id"]]["framework"] == old]
        next_launch = [e for e in first if names[e["id"]]["framework"] == new]
        earlier_finished = len(previous_exit) == 24
        transition = {"from": old, "to": new, "all_previous_finished": earlier_finished, "observed": bool(next_launch)}
        if next_launch:
            assert earlier_finished and ts(next_launch[0]["at"]) >= max(ts(e["at"]) for e in previous_exit)
            last = previous_exit[-1]
            transition |= {"last_previous_exit": last["id"], "last_previous_exit_time": times(last["at"]),
                           "first_next_dispatch": next_launch[0]["id"], "first_next_dispatch_time": times(next_launch[0]["at"]),
                           "seconds": ts(next_launch[0]["at"]) - ts(last["at"])}
        transitions.append(transition)

    gpu1 = next(g for g, index in gpu_indices.items() if index == 1)
    e_finished = ts(capture["e_runner"]["ended_at"])
    gpu1_first = [e for e in dispatch if e["gpu"] == gpu1][:2]
    first_lease = next(e for e in events if e["event"] == "canonical_gpu_lease_acquired" and e["gpu"] == gpu1)
    refill = []
    for event in exits:
        if event["state"] != "COMPLETE":
            continue
        nxt = next((e for e in dispatch if e["gpu"] == event["gpu"] and ts(e["at"]) >= ts(event["at"])), None)
        if nxt is not None:
            refill.append({
                "completed": event["id"], "completed_at": event["at"], "gpu": gpu_indices[event["gpu"]],
                "next_job": nxt["id"], "next_attempt": nxt["attempt"], "dispatch_at": nxt["at"],
                "delay_seconds": ts(nxt["at"]) - ts(event["at"]),
            })
    refill.sort(key=lambda rec: rec["completed_at"])
    gaps = [i for i in refill if i["delay_seconds"] > 22]
    normal_refills = [r["delay_seconds"] for r in refill if r["delay_seconds"] <= 22]

    pauses_audit = []
    for i in pauses:
        exit_event = next((e for e in exits if e["id"] == i["id"] and ts(e["at"]) >= ts(i["at"])), None)
        if exit_event is None:
            pauses_audit.append({"id": i["id"], "gpu": gpu_indices[i["gpu"]], "reason": i["reason"],
                                 "request": times(i["at"]), "state_after_exit": "STILL_DRAINING"})
            continue
        resumed = next((e for e in dispatch if e["id"] == i["id"] and ts(e["at"]) > ts(exit_event["at"])), None)
        earlier_path = Path(exit_event["path"]).name
        pauses_audit.append({"id": i["id"], "gpu": gpu_indices[i["gpu"]], "attempt": earlier_path,
                             "reason": i["reason"], "request": times(i["at"]),
                             "worker_exit": times(exit_event["at"]), "exit_code": exit_event["exit_code"],
                             "state_after_exit": exit_event["state"],
                             "resumed": times(resumed["at"]) if resumed else None,
                             "resumed_attempt": resumed["attempt"] if resumed else None,
                             "resume_gpu": gpu_indices[resumed["gpu"]] if resumed else None,
                             "current_state": names[i["id"]]["status"],
                             "seconds_outside_run": ts(resumed["at"]) - ts(exit_event["at"]) if resumed else None})

    slot_counts = {index: Counter() for index in sorted(gpu_indices.values())}
    gpu0_pu_phase_slots = {}
    for resource in resources:
        for gpu, index in gpu_indices.items():
            count = sum(name.startswith("grid-") and worker["gpu"] == gpu
                        for name, worker in resource["workers"].items())
            assert count <= 2
            slot_counts[index][count] += 1
            if index == 0:
                pu_worker = resource["workers"].get("llama-letter-instruments-a0-42-pu", {})
                progress = pu_worker.get("progress", {})
                label = f'{progress.get("status", "absent")}/{progress.get("phase", "absent")}'
                gpu0_pu_phase_slots.setdefault(label, Counter())[count] += 1
    resource_samples = {index: dict(counter) for index, counter in slot_counts.items()}
    recent_slots = []
    for r in resources[-15:]:
        slots = [sum(name.startswith("grid-") and worker["gpu"] == g for name, worker in r["workers"].items())
                 for g, _ in sorted(gpu_indices.items(), key=lambda t: t[1])]
        recent_slots.append({"at": r["at"], "grid_slots_by_gpu": slots, "host_safe": r["host_safe"]})

    # Retain scheduling meaning for the public view. Historical third-party
    # process identities remain in the original scheduler transcript in the ZIP.
    external_events = [{"at": i["at"], "gpu": gpu_indices[i["gpu"]], "process_count": len(i["pids"])}
                       for i in events if i["event"] == "external_process_change"]
    return {
        "capture": times(capture["capture_started_at"]), "event_count": len(events),
        "dispatches_grid": len(dispatch), "distinct_grid_ids_dispatched": len(first),
        "worker_exits": len(exits), "unique_complete_grid_ids": len(set(e["id"] for e in exits if e["state"] == "COMPLETE")),
        "failures": [i for i in exits if i["state"] == "FAILED"],
        "ordinary_classified_retry_count": sum(e["reason"] == "classified_transient_failure" for e in exits),
        "cooperative_pause_requests": pauses_audit,
        "external_process_count_events": external_events,
        "framework_transitions": transitions,
        "gpu1_handoff": {"e_runner_ended": times(e_finished),
                         "ipa_lease_acquired": times(first_lease["at"]),
                         "first_two_grid_dispatches": [{k: entry[k] for k in ("at", "id", "attempt", "gpu", "pid")}
                                                       for entry in gpu1_first],
                         "seconds_from_e_runner_end_to_first_dispatch": ts(gpu1_first[0]["at"]) - e_finished},
        "accounting": {"unique_matrix_rows": len(grid), "dispatch_identity_unique": True,
                       "first_attempts_follow_matrix_priority": True},
        "same_gpu_completion_to_next_dispatch": refill,
        "refills_within_one_poll_plus_two_seconds": len(normal_refills),
        "median_refill_seconds_among_within_one_poll": median(normal_refills),
        "larger_refill_gaps": gaps,
        "grid_slots_observation_counts": resource_samples,
        "gpu0_grid_slot_observations_by_pu_worker_phase": {k: dict(v) for k, v in gpu0_pu_phase_slots.items()},
        "recent_grid_slots": recent_slots,
        "resource_sample_count": len(resources), "current_admission": queue["gpu_admission"],
        "gpu_snapshot": capture["gpu"], "gpu_apps": capture["gpu_apps"], "locks": capture["locks"],
        "host": queue["resources"]["host"], "host_safe": queue["resources"]["host_safe"],
        "host_unsafe_samples": sum(not r["host_safe"] for r in resources),
        "resource_sample_at": queue["resources"]["at"],
    }


def estimate(capture, grid, durations, pu, resources, raw):
    cutoff = ts(capture["capture_started_at"])
    test_speed = pu.get("recent_median_seconds_per_update")
    # BF16 in the original E production run is the nearest completed
    # full-domain route. PU's native validation receipts provide setup/admission priors.
    e_test = capture["e_eval_prior"]
    e_wall = sum(e_test[c]["seconds"] for c in CONDITIONS)
    pu_release = raw / "jobs/llama-letter-instruments-a0-42-pu" / f"attempt-{pu['attempt']:03d}"
    val_launch = [load(f) for f in pu_release.glob("stages/validation-*/launch.json")]
    wait_per_completed_val = [l["started_unix"] - l["requested_unix"] for l in val_launch]
    validation_admission_overhead = median(wait_per_completed_val) if wait_per_completed_val else 304.0
    evaluation_admission_overhead = validation_admission_overhead
    if pu["committed_validations"]:
        v = pu["committed_validations"][-1]["metrics"]["Normal"]
        val_seconds = v["seconds"]
    else:
        val_seconds = 345.0
    active_stage = pu["phase"]
    planned_per_condition = {c: e_test[c]["seconds"] for c in CONDITIONS}
    pu_training_tail = max(0, 384 - pu["train_steps_done"]) * test_speed
    pu_val_tail = (6 - pu["validations_done"]) * (val_seconds + validation_admission_overhead)
    e_remaining = sum(planned_per_condition[c] * (1 - pu["test"][c]["users"] / pu["test"][c]["required"])
                      for c in CONDITIONS)
    eval_launch_overhead = sum(not pu["test"][c]["committed"] for c in CONDITIONS) * evaluation_admission_overhead
    trained_at = cutoff + pu_training_tail
    eval_at = cutoff + pu_training_tail + pu_val_tail + evaluation_admission_overhead
    finish = cutoff + pu_training_tail + pu_val_tail + e_remaining + eval_launch_overhead

    def proxy(row):
        # Prefer matching causal-ED grid first. Nearby method/data-specific
        # timings avoid treating dataset denominators as interchangeable.
        same = [t for t in durations if t["framework"] == "causal-ed" and t["dataset"] == row["dataset"]
                and t["method"] == row["method"]]
        if not same:
            same = [t for t in durations if t["framework"] == "causal-ed" and t["dataset"] == row["dataset"]]
        if not same:
            same = [t for t in durations if t["dataset"] == row["dataset"]]
        return {
            "optimizer": median(t["optimizer_seconds"] for t in same),
            "validation": median(t["validation_plus_boundary_overhead_seconds"] for t in same),
            "test_per_condition": median(t["test_seconds_from_last_validation_receipt"] / t["physical_test_conditions"] for t in same),
            "source_ids": [t["id"] for t in same],
        }

    def grid_time(row):
        prev = proxy(row)
        progress_metrics = row["train_steps_done"]
        train = (600 - progress_metrics) * prev["optimizer"] / 600
        if row["status"] in ("TRAINING", "VALIDATION_OR_EVALUATION"):
            prefix = Path(row["server_result"]).parent if row["server_result"] else None
            if prefix is None:
                found = next(raw.glob(f"jobs/{row['id']}/attempt-{row['attempt']:03d}/job.json"))
                prefix = found.parent
            u = lines(prefix / "updates.jsonl")[-20:]
            if len(u) >= 5:
                train = (600 - progress_metrics) * median(i["wall_sec"] for i in u)
        val = (6 - row["validations_done"]) * prev["validation"] / 6
        aliases_implied = row["validations_done"] == 6 and row["best_step"] == 600
        physical = 5 if aliases_implied else 10
        completed_test = len(row["best_test_conditions_done"]) + (0 if aliases_implied else len(row["last_test_conditions_done"]))
        remaining_test = max(0, physical - completed_test) * prev["test_per_condition"]
        return {"id": row["id"], "optimizer_seconds_remaining": train, "validation_seconds_remaining": val,
                "test_seconds_remaining": remaining_test, "overhead_seconds": 22.0,
                "model_observations": prev["source_ids"]}

    def remaining_total(p):
        return sum(p[k] for k in ("optimizer_seconds_remaining", "validation_seconds_remaining", "test_seconds_remaining", "overhead_seconds"))

    causal = [row for row in grid if row["framework"] == "causal-ed" and row["status"] != "COMPLETE"]
    decoder = [row for row in grid if row["framework"] == "decoder" and row["status"] != "COMPLETE"]
    causal_cost = [grid_time(row) for row in causal]
    decoder_cost = [grid_time(row) for row in decoder]
    # Current four distinct slots. Assign the pending causal row to the slot
    # with the first completion; use measured initial phase and recent rate.
    active = [remaining_total(g) for r, g in zip(causal, causal_cost) if r["queue_state"] == "ACTIVE"]
    waiting = [remaining_total(g) for r, g in zip(causal, causal_cost) if r["queue_state"] != "ACTIVE"]
    nslots = sum(name.startswith("grid-") for name in resources[-1]["workers"])
    assert nslots >= 1
    slots = active + [0.0] * max(0, nslots - len(active))
    heapq.heapify(slots)
    for seconds in waiting:
        heapq.heappush(slots, heapq.heappop(slots) + seconds)
    causal_end = cutoff + max(slots)
    normal_end = max(ts(r["finished_utc"]) for r in grid if r["framework"] == "ed")

    def simulate(slots_count, dilation):
        slots = [causal_end] * slots_count
        heapq.heapify(slots)
        for p in decoder_cost:
            ready = heapq.heappop(slots)
            heapq.heappush(slots, ready + remaining_total(p) * dilation)
        return max(slots)

    # Conservatively assume one GPU0 slot is lost across most of the BF16
    # stage, with validation/transition pauses. No decoder-only production
    # runtime or sustained production BF16 sharing observed in this snapshot.
    low = simulate(4, 0.88)
    center = simulate(3, 1.0)
    high = simulate(2, 1.15)
    return {
        "capture": times(cutoff),
        "ordinary_ed": {"actual_complete": times(normal_end)},
        "causal_ed": {"estimate_center": times(causal_end), "remaining_components": causal_cost,
                      "15_percent_faster_sensitivity": times(cutoff + 0.85 * (causal_end - cutoff)),
                      "15_percent_slower_sensitivity": times(cutoff + 1.15 * (causal_end - cutoff)),
                      "observed_grid_slots": nslots},
        "decoder_and_all_72": {
            "optimistic_four_slots": times(low), "conservative_three_slot_estimate": times(center),
            "two_slot_sensitivity": times(high), "remaining_components": decoder_cost,
            "assumptions": "Causal-ED times proxy unobserved decoder formal cells, matched by dataset/method when available. "
                           "No formal decoder runtime or sustained PU production BF16 GRID sharing observed at cutoff. "
                           "Schedules assume no retry failures and uninterrupted resource availability. "
                           "Three-slot central estimate is conservative during long BF16; four slots and 12% faster, "
                           "two slots and 15% slower are sensitivity scenarios, not confidence intervals."},
        "pu": {
            "latest_phase": active_stage, "training_elapsed_estimate": times(trained_at),
            "bf16_five_conditions_start_center": times(eval_at),
            "full_artifacts_ready_center": times(finish),
            "faster": times(cutoff + pu_training_tail * 0.97 + pu_val_tail + e_remaining * 0.94 + eval_launch_overhead),
            "slower": times(cutoff + pu_training_tail * 1.12 + pu_val_tail + e_remaining * 1.22 + eval_launch_overhead),
            "training_seconds_per_update": test_speed, "sixth_validation_evidence_seconds_proxy": val_seconds,
            "observed_validation_admission_wait_seconds": sorted(wait_per_completed_val),
            "validation_admission_seconds_proxy": validation_admission_overhead,
            "eval_phase_admission_seconds_proxy": evaluation_admission_overhead,
            "historical_e_llama_full_test_seconds": e_wall, "historical_e_llama_by_condition_seconds": planned_per_condition,
            "technical_ready_definition": "Last phase metrics, predictions and computational result receipt written by "
                                          "existing worker. Independent review time is outside this estimate.",
        },
        "timing_fit": {"unretried_grid_cells": len(durations),
                       "unretried_grid_wall_seconds_quartiles": quantiles([r["wall_seconds"] for r in durations], n=4),
                       "unretried_by_framework_counts": dict(Counter(t["framework"] for t in durations))},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit_snapshot(args.raw, args.out)
