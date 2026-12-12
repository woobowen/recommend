"""Build the 74-cell completion matrix plus the six guarded research cells."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")

def read(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default

def timestamp(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat() if value is not None else None

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("observation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    observation = read(args.observation)
    queue = read(args.raw / "queue.json")
    matrix = read(args.raw / "matrix.json")
    if set(queue["jobs"]) != {spec["id"] for spec in matrix["jobs"]}:
        raise ValueError("Queue and campaign matrix differ")
    if {name: record["state"] for name, record in queue["jobs"].items()} != {
        name: record["state"] for name, record in observation["queue"]["jobs"].items()
    }:
        raise ValueError("Lifecycle states changed between captures")
    rows = []
    for spec in matrix["jobs"]:
        name = spec["id"]
        entry = queue["jobs"][name]
        attempts = entry["attempts"]
        attempt = attempts[-1] if attempts else {}
        deferred = name in observation["deferred"]
        if deferred and (attempts or observation["deferred"][name]["actual_entries"]):
            raise ValueError(f"Deferred cell has execution evidence: {name}")
        row = {
            "id": name, "family": spec["family"], "dataset": spec["dataset"],
            "framework": spec["framework"], "method": spec["method"], "seed": spec["seed"],
            "in_authorized_74": not deferred, "state": "DEFERRED" if deferred else entry["state"],
            "queue_state": entry["state"], "reason": entry.get("reason"),
            "attempts": len(attempts), "exit_code": attempt.get("exit_code"),
            "started_at_utc": attempt.get("started_at"), "ended_at_utc": attempt.get("ended_at"),
            "source_commit": entry["source_commit"], "process_pid": attempt.get("process", {}).get("pid"),
            "gpu_uuid": attempt.get("gpu"), "output_path": attempt.get("path"),
            "b0_step": spec.get("b0_step"), "b0": spec.get("b0"),
            "train_updates": None, "validation_count": None, "best_step": None, "last_step": None,
            "completed_test_conditions": [], "test_active_condition": None, "test_active_users": None,
            "effective_sha256": None, "result_sha256": None,
        }
        if attempts:
            path = args.raw / "jobs" / name / Path(attempt["path"]).name
            effective = path / "effective.json"
            result = read(path / "result.json", {})
            if effective.is_file():
                row["effective_sha256"] = hashlib.sha256(effective.read_bytes()).hexdigest()
            if result:
                row["result_sha256"] = hashlib.sha256((path / "result.json").read_bytes()).hexdigest()
            if entry["state"] == "COMPLETE" and (
                attempt["exit_code"] != 0 or result.get("status") != "COMPLETE" or result.get("id") != name
            ):
                raise ValueError(f"Terminal receipt mismatch: {name}")
            if spec["family"] == "grid":
                progress = read(path / "progress.json", {})
                row["train_updates"] = result.get("steps", progress.get("step"))
                if result:
                    selection = result["selection"]
                    row["validation_count"] = len(selection["validations"])
                    row["best_step"] = selection["best"]["step"]
                    row["last_step"] = result["steps"]
                    row["completed_test_conditions"] = list(result["evaluation"]["best"]["conditions"])
                else:
                    row["validation_count"] = len(list(path.glob("validation-*/validation.json")))
            else:
                selected = result.get("selected") or read(path / "selected.json", {})
                status = read(path / "status.json", {})
                live = observation["captured_worker_files"].get(name, {})
                row["train_updates"] = result.get("updates", selected.get("last", {}).get("step"))
                row["last_step"] = selected.get("last", {}).get("step")
                row["best_step"] = selected.get("best", {}).get("step")
                row["validation_count"] = len(selected.get("validations", []))
                row["completed_test_conditions"] = list(result.get("test", {}))
                if entry["state"] == "ACTIVE" and status.get("phase") == "evaluation":
                    row["test_active_condition"] = status.get("condition")
                    observed = live.get("last_native_row", {}).get("row_index")
                    if observed is not None:
                        row["test_active_users"] = observed + 1
        if entry["state"] == "COMPLETE" and set(row["completed_test_conditions"]) != set(CONDITIONS):
            raise ValueError(f"Completed cell has incomplete tests: {name}")
        rows.append(row)
    if len(rows) != 80 or sum(row["in_authorized_74"] for row in rows) != 74:
        raise ValueError("Unexpected authorized or deferred count")
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = {"observed_at_utc": observation["started_capture_at"], "runner": queue["job_id"], "cells": rows}
    (args.output / "completion-matrix.json").write_text(json.dumps(dataset, indent=2) + "\n")
    with (args.output / "completion-matrix.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(row | {"completed_test_conditions": ",".join(row["completed_test_conditions"])})

if __name__ == "__main__":
    main()
