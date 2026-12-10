"""Verify formal update streams, receipts and observation window from captured bytes."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

GPU0 = "GPU-dfff0e95-1db6-e2f4-3431-55bb852fa0ae"
GPU1 = "GPU-59cac3bd-3645-668b-79c8-839e0d878893"
NUMBERS = ("total_loss", "actor", "forward_kl", "gold_ntp", "max_abs_ratio_delta",
           "gradient_norm_preclip", "wall_sec")


def read(path):
    return json.loads(path.read_bytes())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def require(condition, label):
    if not condition:
        raise ValueError(label)


def stamp(value):
    return datetime.fromisoformat(value)


def run_fields(grid):
    if grid:
        return {"batch": 16, "group": 10, "chunk": 10, "lr": 5e-5, "warmup": 30,
                "ntp_scale": .025, "replay_tol": .01, "target": 600}
    return {"batch": 4, "group": 20, "chunk": 5, "lr": 1e-5, "warmup": 24,
            "ntp_scale": .1, "replay_tol": .001, "target": 384}


def validate_update(row, protocol, schedule, description):
    step = row["step"]
    n = protocol["batch"] * protocol["group"]
    b = protocol["batch"]
    rules = {
        "formal mathematics": all(math.isfinite(row[key]) for key in NUMBERS),
        "four-position IPA": row["coefficients"] == n * 4,
        "batch, group, chunk": (row["groups"], row["candidates_per_group"], row["candidate_chunk"])
        == (b, protocol["group"], protocol["chunk"]),
        "window schedule": row["training_row_indices"] == schedule[(step - 1) * b:step * b],
        "optimizer window and time": row["windows"] == b and row["wall_sec"] > 0,
        "reward denominator": sum(row["reward_counts_percent"].values()) == n,
        "candidate counts": 0 <= row["exact"] <= row["valid"] <= n and 0 <= row["duplicates"] <= n,
        "coefficient counts": 0 <= row["nonzero_coefficients"] <= row["coefficients"],
        "zero-group counts": all(0 <= row[key] <= b for key in ("zero_coefficient_groups", "zero_reward_groups")),
        "parameter gradients": row["trainable_tensors_with_grad"] > 0
        and not row["frozen_tensors_with_grad"] and row["gradient_norm_preclip"] >= 0,
        "existing replay tolerance": 0 <= row["max_abs_ratio_delta"] <= protocol["replay_tol"],
        "LR": math.isclose(row["lr"], protocol["lr"] * min(1.0, step / protocol["warmup"]),
                           rel_tol=1e-12),
        "loss composition": math.isclose(row["total_loss"],
                                         row["actor"] + .04 * row["forward_kl"]
                                         + protocol["ntp_scale"] * row["gold_ntp"],
                                         rel_tol=2e-6, abs_tol=1e-8),
        "clip reporting": row["gradient_clipped"] == (row["gradient_norm_preclip"] > 1.0),
    }
    for name, valid in rules.items():
        require(valid, f"{description} step {step}: {name}")


def validation_receipts(attempt, grid):
    receipts = sorted(attempt.glob("validation-*/validation.json") if grid else
                      attempt.glob("stages/validation-*/receipt.json"))
    result = []
    for path in receipts:
        row = read(path)
        if grid:
            native = path.with_name("Normal.jsonl")
            data = native.read_bytes()
            preds = [json.loads(line) for line in data.splitlines()]
            metrics = row["metrics"]
            require(len(preds) == 512 == metrics["users"], str(native))
            require(len({item["user_id"] for item in preds}) == 512, f"Duplicates in {native}")
            require(hashlib.sha256(data).hexdigest() == row["predictions"]["sha256"], str(native))
            for key in ("recall@5", "recall@10", "ndcg@5", "ndcg@10"):
                actual = math.fsum(item["metrics"][key] for item in preds) / len(preds)
                require(math.isclose(actual, metrics[key], rel_tol=0, abs_tol=1e-7), f"{native} {key}")
            result.append({"path": str(path), "step": row["step"], "metrics": metrics})
        else:
            result.append({"path": str(path), "receipt": row})
    return result


def evaluate_receipts(attempt, grid):
    receipts = sorted(attempt.glob("test-*/*/result.json") if grid else
                      attempt.glob("stages/evaluation-*/receipt.json"))
    result = {}
    for path in receipts:
        obj = read(path)
        if grid:
            cell = f"{path.parents[1].name}/{obj['condition']}"
            require(obj["metrics"]["users"] == obj["axis"]["users"] and
                    len(obj["predictions"]["sha256"]) == 64, str(path))
            result[cell] = obj
        else:
            result[str(path.relative_to(attempt))] = obj
    return result


def summarize_attempt(attempt, grid, anchor):
    protocol = run_fields(grid)
    if grid:
        configuration = attempt / "effective.json"
        schedule = read(configuration)["schedule"]["indices"] if configuration.exists() else []
        update_files = [attempt / "updates.jsonl"]
        delta_files = [attempt / "first-update-audit.json"]
    else:
        schedule = None
        update_files = sorted(attempt.glob("stages/train-*/updates.jsonl"))
        delta_files = sorted(attempt.glob("stages/train-*/first_update_parameter_delta.json"))
    rows = []
    for file in update_files:
        if not file.exists():
            continue
        if not grid:
            schedule = read(file.with_name("identity.json"))["schedule_indices"]
        current = read_jsonl(file)
        for row in current:
            validate_update(row, protocol, schedule, str(file))
        rows.extend(current)
    deltas = []
    for file in delta_files:
        if not file.is_file():
            continue
        raw = read(file)
        count = len(raw["changed_parameter_tensors"] if grid else raw["changed_lora_tensors"])
        frozen = raw["frozen_model_parameter_versions_unchanged"] if grid else raw["unchanged_frozen_version_counters"]
        require(count > 0 and frozen, str(file))
        deltas.append({"step": raw["step"], "changed_tensors": count, "frozen_versions_stable": frozen})
    validation = validation_receipts(attempt, grid)
    conditions = evaluate_receipts(attempt, grid)
    observed = {"update_count": len(rows), "parameter_delta": deltas,
                "validation": validation, "certified_test_conditions": conditions}
    if grid and validation:
        best = max(validation, key=lambda row: (row["metrics"]["recall@5"], -row["step"]))
        observed["best_normal"] = {"step": best["step"], **best["metrics"]}
    if (attempt / "result.json").is_file():
        result = read(attempt / "result.json")
        observed["worker_result_status"] = result["status"]
        if grid and result["status"] == "COMPLETE":
            require(len(validation) == 6 and result["selection"]["best"]["step"] == best["step"], str(attempt))
            require(set(conditions) == {f"test-{purpose}/{name}" for purpose in result["evaluation"]
                                      for name in ("Normal", "S2", "S3a", "S3b", "S4")}, str(attempt))
    if not rows:
        return observed
    steps = [row["step"] for row in rows]
    require(steps == list(range(steps[0], steps[-1] + 1)), f"Noncontiguous steps in {attempt}")
    indices = [index for row in rows for index in row["training_row_indices"]]
    require(len(indices) == len(set(indices)), f"Repeated schedule index in {attempt}")
    first_end = rows[0]["end_monotonic_ns"] + anchor["unix_ns_at_end"] - anchor["monotonic_ns_at_end"]
    last_end = rows[-1]["end_monotonic_ns"] + anchor["unix_ns_at_end"] - anchor["monotonic_ns_at_end"]
    return {**observed, "updates_from": steps[0], "updates_through": steps[-1], "windows": len(indices),
            "first_update_end_utc_from_anchored_monotonic": datetime.fromtimestamp(first_end/1e9, timezone.utc).isoformat(),
            "latest_update_end_utc_from_anchored_monotonic": datetime.fromtimestamp(last_end/1e9, timezone.utc).isoformat(),
            "range": {name: [min(row[name] for row in rows), max(row[name] for row in rows)] for name in NUMBERS},
            "median_steady_update_seconds": statistics.median([row["wall_sec"] for row in rows if row["step"] > 2]
                                                               or [row["wall_sec"] for row in rows]),
            "clip_count": sum(row["gradient_clipped"] for row in rows),
            "last": rows[-1]}


def observations(paths):
    values = sorted((read(path) for path in paths), key=lambda value: stamp(value["started_capture_at"]))
    assert values
    start, end = [stamp(values[index]["started_capture_at"]) for index in (0, -1)]
    timeline = []
    for value in values:
        queue = value["queue"]
        jobs = {}
        for job, payload in value["worker_evidence"].items():
            logs = [log for log in payload["logs"] if Path(log["file"]).name == "updates.jsonl"]
            latest = max((row for log in logs for msg in log["raw_complete_lines"] for row in (json.loads(msg),)),
                         default={}, key=lambda row: row["step"])
            live = queue["jobs"][job]
            progress = payload["metadata"].get("progress.json", payload["metadata"].get("status.json", {}))
            jobs[job] = {"state": live["state"], "progress": progress,
                         "latest_update": {key: latest[key] for key in ("step", "windows", *NUMBERS) if key in latest}}
        timeline.append({"at": value["started_capture_at"], "runner": value["runner"].get("status"),
                         "counts": dict(Counter(job["state"] for job in queue["jobs"].values())),
                         "E_predictions": sum(info["rows_from_contiguous_index"]
                                              for info in value["e_original"]["conditions"].values()),
                         "gpus": {gpu: {key: view[key] for key in ("used", "free", "util", "index")}
                                  for gpu, view in value["fresh_gpus"].items()}, "jobs": jobs})
    actual_update_observed = any(entry["latest_update"] for entry in timeline[0]["jobs"].values())
    if not actual_update_observed:
        raise ValueError("First sample had no genuine optimizer update")
    return start, end, timeline


def host_summary(resources):
    if len(resources) < 2:
        return {}
    first, last = (resources[i]["host"] for i in (0, -1))
    ticks = [b - a for a, b in zip(first["cpu_ticks"], last["cpu_ticks"], strict=True)]
    gauges = ("memory_available_bytes", "output_disk_free_bytes", "output_disk_free_inodes")
    return {
        "non_idle_cpu_pct": 100 * (sum(ticks) - ticks[3] - ticks[4]) / sum(ticks),
        "minima": {key: min(sample["host"][key] for sample in resources) for key in gauges},
        "vmstat_counter_delta": {key: last["vmstat"][key] - first["vmstat"][key]
                                 for key in first["vmstat"]},
        "source_io_counters_start": first["output_diskstats"],
        "source_io_counters_end": last["output_diskstats"],
    }


def dispatch_checks(root, queue, resources, events):
    planned = [job["id"] for job in read(root / "matrix.json")["jobs"] if job["family"] == "grid"]
    launches = [event for event in events if event["event"] == "dispatch"]
    actual = [event["id"] for event in launches if event["attempt"] == 1 and event["id"].startswith("grid-")]
    require(actual == planned[:len(actual)], "Observed GRID first attempts diverged from approved claim order")
    pu = [event for event in launches if event["id"].startswith("llama-")]
    require(len(pu) == 1 and pu[0]["id"] == "llama-letter-instruments-a0-42-pu"
            and pu[0]["gpu"] == GPU0, "Unexpected LLaMA dispatch")
    approval = [event for event in events if event["event"] == "scoped_gpu0_grid_sharing_authorized"]
    require(len(approval) == 1 and approval[0]["permit"]["scope"] == "grid_only"
            and approval[0]["permit"]["gpu"] == GPU0, "Official permissions missing")
    preflight = read(root / "preflight" / "readout" / "check.json")
    require(queue["grid_preflight"]["status"] == "PASSED" and preflight["cuda_rng_verified"]
            and len(preflight["updates"]) == 2 and preflight["validation"]["users"] == 512,
            "Real GPU preflight has no successful complete receipt")
    token_to_job = {attempt["token"]: job for job, state in queue["jobs"].items()
                    for attempt in state["attempts"]}
    co_resident = 0
    for sample in resources:
        apps = sample["gpus"][GPU0]["apps"]
        owned = {token_to_job[app["marker"]] for app in apps if app["marker"] in token_to_job}
        co_resident += len({name for name in owned if name.startswith("grid-")}) >= 2 and pu[0]["id"] in owned
    next_claims = []
    for exit in [event for event in events if event["event"] == "worker_exit" and event["state"] == "COMPLETE"]:
        following = next((event for event in launches if event["gpu"] == exit["gpu"]
                          and stamp(event["at"]) >= stamp(exit["at"])), None)
        if following:
            next_claims.append({"completed": exit["id"], "end_at": exit["at"], "next": following["id"],
                                "next_started_at": following["at"],
                                "delay_seconds": (stamp(following["at"]) - stamp(exit["at"])).total_seconds()})
    return {"grid_first_attempt_claim_order": actual,
            "window_gpu0_two_grid_and_pu_samples": co_resident,
            "real_gpu_preflight": queue["grid_preflight"], "automatic_refills": next_claims}


def build(root, paths, resolved=None):
    anchor = read(root / "source-capture.json")
    queue = read(root / "queue.json")
    start, end, timeline = observations(paths)
    resource_rows = [row for row in read_jsonl(root / "resources.jsonl") if start <= stamp(row["at"]) <= end]
    stages = read_jsonl(root / "events.jsonl")
    jobs = {}
    settings = {}
    decoded = read(resolved)["configs"] if resolved else None
    for path in sorted((root / "jobs").glob("*/attempt-*")):
        job_id = path.parent.name
        jobs.setdefault(path.parent.name, {})[path.name] = summarize_attempt(
            path, job_id.startswith("grid-"), anchor)
        effective = path / "effective.json"
        if decoded is not None and effective.is_file():
            payload = read(effective)
            digest = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
            require(digest == decoded[job_id]["full_resolved_config_sha256"],
                    f"Live configuration differs from validated specification: {job_id}, {path.name}")
            settings.setdefault(job_id, {})[path.name] = digest
    monitoring = {"observed_from": start.isoformat(), "observed_through": end.isoformat(),
                  "elapsed_seconds": (end - start).total_seconds(), "human_observation_count": len(timeline),
                  "server_samples_in_window": len(resource_rows)}
    gpu_peaks = {gpu: {
        "observed_max_used_mib": max(row["gpus"][gpu]["used"] for row in resource_rows),
        "observed_min_free_mib": min(row["gpus"][gpu]["free"] for row in resource_rows),
        "sampled_max_util_pct": max(row["gpus"][gpu]["util"] for row in resource_rows),
    } for gpu in (GPU0, GPU1)} if resource_rows else {}
    return {"scope": ("Exact captured update logs and worker-generated test receipts, user-level recomputation "
                      "of captured GRID validation; monitoring uses first observed actual updates to latest check."),
            "monitoring": monitoring, "timeline": timeline, "gpu_peaks": gpu_peaks, "jobs": jobs,
            "host": host_summary(resource_rows),
            "dispatch_checks": dispatch_checks(root, queue, resource_rows, stages),
            "live_effective_config_sha256": settings,
            "capture_cutoff_utc": anchor["captured_at_end"], "current_counts": Counter(
                job["state"] for job in queue["jobs"].values()),
            "events": [row for row in stages if row["event"] in ("dispatch", "worker_exit",
                         "pu_phase_admit", "grid_gpu_regression_exit", "scoped_gpu0_grid_sharing_authorized")]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("observations", nargs="+", type=Path)
    parser.add_argument("--resolved-configs", type=Path)
    options = parser.parse_args()
    print(json.dumps(build(options.raw, options.observations, options.resolved_configs),
                     default=dict, indent=2, allow_nan=False))
