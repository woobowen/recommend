"""Recompute launch, optimizer health, resource and state evidence at the cutoff."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

PU = "llama-letter-instruments-a0-42-pu"
QU = "llama-letter-instruments-a0-42-qu"
CORE = ("total_loss", "actor", "forward_kl", "gold_ntp", "gradient_norm_preclip",
        "max_abs_ratio_delta", "wall_sec")


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def bounds(values):
    return {"min": min(values), "median": median(values), "max": max(values)}


def summarize(raw, monitor):
    manifest = read(raw / "files.json")
    for name, item in manifest["files"].items():
        body = (raw / name).read_bytes()
        if len(body) != item["bytes_copied"] or sha256(body).hexdigest() != item["sha256"]:
            raise ValueError(f"Remote evidence content mismatch: {name}")

    start, middle, end = [read(monitor / f"T{minute:02}.json") for minute in (0, 15, 30)]
    at0, at30 = [datetime.fromisoformat(s["started_capture_at"]) for s in (start, end)]
    if (at30 - at0).total_seconds() < 1800:
        raise ValueError("Fewer than 30 minutes in the independent timestamps")
    check = read(monitor / "monitor_health.json")
    observed_steps = [sample["steps"][-1] for sample in check["observations"]]
    at_end = end["queue"]["jobs"]
    original = read(raw / "cutover/original-queue.json")
    matrix = read(raw / "campaign/matrix.json")
    old_matrix = read(raw / "cutover/original-matrix.json")
    transfer = read(raw / "cutover/handoff.json")
    assert len(matrix["jobs"]) == 80 and len(at_end) == 80
    assert len({job["id"] for job in matrix["jobs"]}) == 80 and matrix["jobs"][:73] == old_matrix["jobs"]
    for name, state in original["jobs"].items():
        if state["state"] == "COMPLETE":
            assert at_end[name]["state"] == "COMPLETE" and at_end[name]["attempts"] == state["attempts"]
        assert at_end[name]["source_commit"] == original["commit"]

    qu = at_end[QU]
    qu_dir = raw / "attempts" / QU / Path(qu["attempts"][qu["attempt"] - 1]["path"]).name
    stage = qu_dir / "stages/train-000064"
    updates = [entry for entry in lines(stage / "updates.jsonl") if entry["step"] <= observed_steps[-1]]
    identity = read(stage / "identity.json")
    delta = read(stage / "first_update_parameter_delta.json")
    effective = read(qu_dir / "effective.json")
    assert identity["method"] == effective["method"] == "QU"
    assert identity["job_id"] == effective["job_id"] == QU
    assert effective["source_commit"] == qu["source_commit"]
    assert delta["step"] == 1 and delta["changed_lora_tensors"] and delta["unchanged_frozen_version_counters"]
    assert [row["step"] for row in updates] == list(range(1, observed_steps[-1] + 1))
    schedule = identity["schedule_indices"]
    for index, row in enumerate(updates):
        assert row["training_row_indices"] == schedule[index * 4:(index + 1) * 4]
        assert all(math.isfinite(row[k]) for k in CORE)
        assert not row["frozen_tensors_with_grad"] and row["windows"] == row["groups"] == 4
        assert row["candidates_per_group"] == 20 and row["candidate_chunk"] == 5
        assert row["max_abs_ratio_delta"] <= effective["replay_ratio_tolerance"]
        assert math.isclose(row["total_loss"], row["actor"] + effective["beta"] * row["forward_kl"]
                            + effective["lambda_ntp"] * row["gold_ntp"], rel_tol=1e-12)
    samples = [row for row in lines(raw / "campaign/resources.jsonl")
               if at0 <= datetime.fromisoformat(row["at"]) <= at30]
    events = lines(raw / "campaign/events.jsonl")
    interval_events = [row for row in events if at0 <= datetime.fromisoformat(row["at"]) <= at30]
    assert len(samples) >= 85
    timings = [datetime.fromisoformat(row["at"]) for row in samples]
    gpu_stats = {}
    for gpu, info in end["fresh_gpus"].items():
        series = [row["gpus"][gpu] for row in samples]
        slot_counts = Counter()
        for row in samples:
            on_card = [name for name, worker in row["workers"].items() if worker["gpu"] == gpu]
            count = (sum(name.startswith("llama-") for name in on_card),
                     sum(name.startswith("grid-") for name in on_card))
            assert count[0] <= 1 and count[1] <= 2
            slot_counts[f"{count[0]} LLaMA / {count[1]} GRID"] += 1
        gpu_stats[gpu] = {"index": info["index"], "peak_used_mib": max(row["used"] for row in series),
                          "minimum_free_mib": min(row["free"] for row in series),
                          "real_samples_by_logical_slots": dict(slot_counts)}
    host_keys = ("memory_available_bytes", "output_disk_free_bytes", "output_disk_free_inodes")
    host_stats = {key: min(row["host"][key] for row in samples) for key in host_keys}
    first_host, last_host = samples[0]["host"], samples[-1]["host"]
    ticks = [b - a for a, b in zip(first_host["cpu_ticks"], last_host["cpu_ticks"], strict=True)]
    duration = (timings[-1] - timings[0]).total_seconds()
    io_stats = {
        "cpu_busy_fraction": (sum(ticks) - ticks[3] - ticks[4]) / sum(ticks),
        "cpu_iowait_fraction": ticks[4] / sum(ticks),
        "oom_kill_delta": last_host["vmstat"]["oom_kill"] - first_host["vmstat"]["oom_kill"],
        "all_host_admission_samples_safe": all(row["host_safe"] for row in samples),
        "disk_read_MiB_s": (int(last_host["output_diskstats"][3]) -
                            int(first_host["output_diskstats"][3])) / (2048 * duration),
        "disk_write_MiB_s": (int(last_host["output_diskstats"][7]) -
                             int(first_host["output_diskstats"][7])) / (2048 * duration),
    }

    outcomes = {}
    for cell in matrix["jobs"]:
        name = cell["id"]
        status = at_end[name]
        framework = cell["framework"]
        observation = end["worker_evidence"].get(name, {}).get("metadata", {})
        phase = (observation.get("progress.json") or observation.get("status.json") or {}).get("phase")
        label = phase if status["state"] == "ACTIVE" and phase else status["state"]
        outcomes.setdefault(framework, Counter())[label] += 1

    return {
        "start": start["started_capture_at"], "middle": middle["started_capture_at"],
        "end": end["started_capture_at"], "interval_seconds": (at30 - at0).total_seconds(),
        "formal_next_method": QU, "attempt": qu["attempt"], "gpu_uuid": qu["gpu"],
        "sample_steps": observed_steps, "optimizer_updates": len(updates),
        "training_windows": sum(row["windows"] for row in updates),
        "first_update_changed_lora_tensors": len(delta["changed_lora_tensors"]),
        "first_update_compared_lora_tensors": delta["compared_lora_tensors"],
        "first_update_frozen_version_counters_unchanged": delta["unchanged_frozen_version_counters"],
        "update_statistics": {key: bounds([row[key] for row in updates]) for key in CORE},
        "full_update_aggregates": {
            key: sum(row[key] for row in updates)
            for key in ("valid", "exact", "duplicates", "zero_coefficient_groups", "zero_reward_groups",
                        "nonzero_coefficients", "coefficients", "groups", "windows")
        },
        "real_resource_samples": len(samples),
        "maximum_resource_sample_gap_seconds": max((b - a).total_seconds()
                                                   for a, b in zip(timings, timings[1:])),
        "gpus": gpu_stats, "minimum_host_resources": host_stats, "host_activity": io_stats,
        "events_during_window": dict(Counter(event["event"] for event in interval_events)),
        "handoff_drain": {name: {key: value for key, value in state.items() if key != "boundary"}
                          for name, state in transfer["drained"].items()},
        "outcomes": {key: dict(value) for key, value in outcomes.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("monitor", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.raw, args.monitor), indent=2, allow_nan=False))
