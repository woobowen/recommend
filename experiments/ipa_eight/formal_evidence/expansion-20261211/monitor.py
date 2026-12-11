"""Read a first real formal optimizer update, then observe at 15 and 30 minutes."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time

CORE = ("total_loss", "actor", "forward_kl", "gold_ntp", "gradient_norm_preclip", "max_abs_ratio_delta")


def observation(args):
    command = [sys.executable, "-B", "-m", "experiments.ipa_eight.formal_server", "observe",
               args.commit, args.job, "--active-only"]
    return json.loads(subprocess.check_output(command, timeout=50))


def updates(observation, name):
    record = observation.get("worker_evidence", {}).get(name, {})
    return [json.loads(line) for log in record.get("logs", []) if log["file"].endswith("/updates.jsonl")
            for line in log["raw_complete_lines"]]


def record(path, data):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def report(observed, name, rows):
    queue = observed["queue"]
    status = queue["jobs"][name]
    if status["state"] not in {"ACTIVE", "COMPLETE"} or not rows:
        raise RuntimeError(f"Formal LLaMA not progressing: {status}")
    for row in rows:
        if (not all(math.isfinite(row[key]) for key in CORE)
                or row["max_abs_ratio_delta"] > 0.001 or row["frozen_tensors_with_grad"]
                or row["gradient_norm_preclip"] <= 0 or row["windows"] != 4):
            raise RuntimeError(f"Formal optimizer health check failed at step {row['step']}")
    return {"at": observed["started_capture_at"], "attempt": status["attempt"],
            "steps": [row["step"] for row in rows], "last_update": rows[-1],
            "gpu": status["gpu"], "runner": observed["runner"]["status"]}


def watch(args):
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"llama-letter-instruments-a0-42-{args.method.lower()}"
    deadline = time.monotonic() + args.start_timeout
    while time.monotonic() < deadline:
        observed = observation(args)
        if observed["runner"].get("status") not in {"RUNNING", "ACCEPTED"}:
            record(args.output / "startup_failure.json", observed)
            raise RuntimeError(f"Runner not active: {observed['runner']}")
        if observed["queue"]["job_id"] == args.job:
            state = observed["queue"]["jobs"][name]["state"]
            if state in {"FAILED", "BLOCKED"}:
                record(args.output / "startup_failure.json", observed)
                raise RuntimeError(f"{name} ended with state {state}")
            rows = updates(observed, name)
            if rows:
                break
        time.sleep(20)
    else:
        raise TimeoutError("No formal optimizer update within local observation deadline")

    start = time.monotonic()
    snapshots = []
    for minute in (0, 15, 30):
        if minute:
            until = start + 60 * minute
            while time.monotonic() < until:
                time.sleep(min(30, max(0, until - time.monotonic())))
            observed = observation(args)
            rows = updates(observed, name)
        record(args.output / f"T{minute:02}.json", observed)
        entry = report(observed, name, rows)
        if snapshots and (entry["attempt"] != snapshots[0]["attempt"]
                          or entry["steps"][-1] <= snapshots[-1]["steps"][-1]):
            raise RuntimeError("Attempt changed or the completed optimizer cursor failed to increase")
        snapshots.append(entry)
        print(minute, entry["at"], entry["attempt"], entry["steps"][-1], flush=True)
    first, last = map(datetime.fromisoformat, (snapshots[0]["at"], snapshots[-1]["at"]))
    if (last - first).total_seconds() < 1800:
        time.sleep(max(2, 1802 - (last - first).total_seconds()))
        observed = observation(args)
        snapshots[-1] = report(observed, name, updates(observed, name))
        record(args.output / "T30.json", observed)
        last = datetime.fromisoformat(snapshots[-1]["at"])
    if (last - first).total_seconds() < 1800:
        raise RuntimeError("Server evidence does not establish a 30-minute interval")
    record(args.output / "monitor_health.json", {
        "job": args.job, "method": name, "observations": snapshots,
        "interval_seconds": (last - first).total_seconds(),
        "local_elapsed_seconds": time.monotonic() - start,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commit")
    parser.add_argument("job")
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", default="QU")
    parser.add_argument("--start-timeout", type=int, default=4 * 3600)
    watch(parser.parse_args())
