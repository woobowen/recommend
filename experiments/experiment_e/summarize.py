"""Recompute bounded E reward, resource and per-condition metrics from job artifacts."""

import argparse
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path
from statistics import median


def json_lines(path):
    if not path.exists():
        return
    with path.open() as stream:
        yield from map(json.loads, stream)


def aggregate_stages(path):
    stats = defaultdict(lambda: {"invocations": 0, "total_sec": 0.,
                                 "max_allocated_B": 0, "max_reserved_B": 0})
    for entry in json_lines(path):
        phase = stats[entry["stage"]]
        phase["invocations"] += 1
        phase["total_sec"] += entry["wall_sec"]
        phase["max_allocated_B"] = max(phase["max_allocated_B"], entry["peak_allocated_B"])
        phase["max_reserved_B"] = max(phase["max_reserved_B"], entry["peak_reserved_B"])
        phase["max_process_rss_kb"] = max(
            phase.get("max_process_rss_kb", 0), int(entry["self"]["VmHWM"].split()[0]))
        phase["min_host_available_kb"] = min(
            phase.get("min_host_available_kb", float("inf")),
            int(entry["host"]["MemAvailable"].split()[0]))
        phase["last_read_bytes"] = int(entry["io"]["read_bytes"])
        phase["last_write_bytes"] = int(entry["io"]["write_bytes"])
    return dict(stats)


def compare_candidates(folder, steps):
    records = defaultdict(list)
    for row in json_lines(folder / "candidates.jsonl"):
        candidates = row["candidates"]
        valid = row["valid"]
        rewards = [int(v and candidate == row["target"]) for v, candidate in zip(valid, candidates)]
        assert all(len(c) == 4 for c in candidates)
        assert rewards == row["reward"]
        baseline = sum(rewards) / len(rewards)
        assert all(math.isclose(a, r - baseline, abs_tol=5e-8)
                   for a, r in zip(row["advantages"], rewards))
        records[row["step"]].append(
            (sum(rewards), len(candidates), valid.count(False), len(candidates) - len(set(map(tuple, candidates)))))
    for step in steps:
        data = records[step["step"]]
        if len(data) == step["groups"]:
            assert sum(r[0] for r in data) == step["hit"]
            assert sum(r[0] > 0 for r in data) == step["any"]
            assert sum(0 < r[0] < r[1] for r in data) == step["mixed"]
            assert sum(r[2] for r in data) == step["invalid"]
            assert sum(r[3] for r in data) == step["duplicates"]
    return sum(map(len, records.values()))


def summarize_train(folder):
    steps = list(json_lines(folder / "updates.jsonl"))
    profile = aggregate_stages(folder / "stages.jsonl")
    if not steps:
        return {"steps": [], "profile": profile}
    diagnostic_rows = compare_candidates(folder, steps)
    counts = {key: sum(step[key] for step in steps)
              for key in ("groups", "hit", "any", "mixed", "zero", "one", "invalid", "duplicates")}
    candidates = counts["groups"] * steps[0]["candidates_per_group"]
    durations = [row["wall_sec"] for row in steps]
    return {
        "steps": steps, "complete_updates": len(steps),
        "pid": steps[0]["pid"], "raw_diagnostic_rows_checked": diagnostic_rows,
        "profile": profile, "counts": counts, "candidates": candidates,
        "exact_rate": counts["hit"] / candidates, "any_group_rate": counts["any"] / counts["groups"],
        "mixed_group_rate": counts["mixed"] / counts["groups"],
        "duplicate_candidate_rate": counts["duplicates"] / candidates,
        "invalid_candidate_rate": counts["invalid"] / candidates,
        "warmup_step_wall_sec": durations[0], "steady_median_wall_sec": median(durations[1:] or durations),
        "history_range": [min(itertools.chain.from_iterable(s["history_lengths"] for s in steps)),
                          max(itertools.chain.from_iterable(s["history_lengths"] for s in steps))],
    }


def summarize_eval(folder):
    summary_path = folder / "summary.json"
    if not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text())
    for condition, values in summary.items():
        file = folder / (condition + ".jsonl")
        if not file.exists():
            file = folder / condition / "predictions.jsonl"
        users = set()
        measurements = defaultdict(list)
        for row in json_lines(file):
            assert row["user_id"] not in users
            users.add(row["user_id"])
            for field, metric in row["metrics"].items():
                measurements[field].append(metric)
        assert users and len(users) == values["users"]
        for field, series in measurements.items():
            assert len(series) == len(users)
            value = math.fsum(series) / len(users)
            assert math.isclose(value, values[field], abs_tol=1e-7)
    return {"conditions": summary, "profile": aggregate_stages(folder / "stages.jsonl"),
            "per_user_metrics_recomputed": True}


def summarize_job(root):
    output = root / "output"
    gpu_log = list(json_lines(output / "gpu.jsonl"))
    preflight_path = output / "preflight_gpu.json"
    status = json.loads((root / "query.json").read_text())
    request = json.loads((root / "request.json").read_text())
    uuid = request["env"]["CUDA_VISIBLE_DEVICES"]
    preflight = json.loads(preflight_path.read_text()) if preflight_path.exists() else None
    training = {p.name: summarize_train(p) for p in sorted(output.glob("train-*")) if p.is_dir()}
    train_pids = {data["pid"] for data in training.values() if "pid" in data}
    gpu_process_peaks = {}
    dual_samples = []
    for row in gpu_log:
        apps = {int(app["pid"]): int(app["used_memory"])
                for app in row["apps"] if app["gpu_uuid"] == uuid and app["used_memory"].isdigit()}
        for pid, memory in apps.items():
            gpu_process_peaks[pid] = max(gpu_process_peaks.get(pid, 0), memory)
        if len(train_pids) > 1 and train_pids <= apps.keys():
            dual_samples.append(row["unix"])
    overlapping_steps = []
    for a, b in itertools.combinations(training.values(), 2):
        for u in a["steps"]:
            for v in b["steps"]:
                end = min(u["end_unix"], v["end_unix"])
                start = max(u["end_unix"] - u["wall_sec"], v["end_unix"] - v["wall_sec"])
                if end > start:
                    overlapping_steps.append([u["step"], v["step"], end - start])
    physical_peak = max((int(device["memory.used"]) for row in gpu_log for device in row["devices"]
                         if device["uuid"] == uuid), default=None)
    host = [row["loadavg"].split()[:3] for row in gpu_log]
    return {
        "job": status["job_id"], "status": status["status"], "exit_code": status["exit_code"],
        "commit": request["capture_version"], "physical_gpu": uuid,
        "sampled_gpu_memory_peak_MiB": physical_peak, "sampled_gpu_process_peak_MiB": gpu_process_peaks,
        "sampled_wall_sec": gpu_log[-1]["unix"] - gpu_log[0]["unix"] if gpu_log else None,
        "sampled_both_resident_count": len(dual_samples), "overlapping_training_updates": overlapping_steps,
        "host_loadavg_start_end": [host[0], host[-1]] if host else None, "preflight": preflight,
        "training": training, "reload": aggregate_stages(output / "reload" / "stages.jsonl"),
        "evaluation": summarize_eval(output / "evaluation"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_directories", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([summarize_job(path) for path in args.job_directories], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
