"""Recompute the lifecycle and evaluator equivalence receipts from raw records."""

import argparse
from datetime import datetime
import json
from pathlib import Path


CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")
METRIC_RUNTIME_FIELDS = {"seconds", "generation_seconds", "allocator_peak_allocated_bytes",
                         "allocator_peak_reserved_bytes"}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def without(row, fields):
    return {name: value for name, value in row.items() if name not in fields}


def result(history, attempt):
    status = read(attempt / "terminal-query.json")
    cleanup = read(attempt / "cleanup.json")
    observation = status["workgroup_observation"]
    assert status["status"] == "SUCCEEDED" and status["exit_code"] == 0
    assert status["cleanup_verified"] and not cleanup["events"]
    for key in ("owned_live", "unconfirmed_live", "unsupported_live", "zombies", "scan_errors"):
        assert not observation[key], observation
    worker = attempt / "output/QLU"
    stages = rows(attempt / "output/queue.jsonl")
    (exit_stage,) = [entry for entry in stages if entry["event"] == "exit"]
    assert exit_stage["returncode"] == 0
    parent = exit_stage["pid"]
    trace = rows(attempt / "members.jsonl")
    pools = []
    for entry in trace:
        task = entry["member"]
        if any(arg.endswith("/torch/_inductor/compile_worker/__main__.py")
               for arg in task.get("argv", ())) and task.get("ppid") == parent:
            pools.append(task["pid"])
    (pool,) = set(pools)
    pool_trace = [entry for entry in trace if entry["member"]["pid"] == pool]
    assert pool_trace[-1]["event"] == "no_longer_observed"
    (parent_last,) = [entry for entry in trace if entry["member"]["pid"] == parent
                      and entry["event"] == "no_longer_observed"]
    # Process creation evidence independently identifies the owner implementation.
    created = rows(worker / "process-creation.jsonl")
    assert any(entry["pid"] == parent
               and "pool = SubprocPool(get_compile_threads())" in "".join(entry["stack"])
               for entry in created)
    comparator = {}
    for condition in CONDITIONS:
        scope = Path("evaluation") / condition
        expected = rows(history / scope / "predictions.jsonl")
        actual = rows(worker / scope / "predictions.jsonl")
        assert len(actual) == len(expected) == 4
        assert [without(row, {"generation_seconds"}) for row in actual] == [
            without(row, {"generation_seconds"}) for row in expected
        ], condition
        assert without(read(worker / scope / "metrics.json"), METRIC_RUNTIME_FIELDS) == without(
            read(history / scope / "metrics.json"), METRIC_RUNTIME_FIELDS), condition
        comparator[condition] = {"rows": len(actual), "candidates": sum(len(row["candidates"]) for row in actual),
                                 "identical_at_full_recorded_precision": True}
    initial = cleanup["initial_observation"]
    return {"job_id": status["job_id"], "status": status["status"], "queue_pid": status["worker"]["pid"],
            "eval_pid": parent, "pool_pid": pool,
            "launcher_to_pool_audit_logged": True, "pool_observations": pool_trace,
            "pool_not_observed_before_reaped_evaluator": pool_trace[-1]["at"] < parent_last["at"],
            "initially_alive_after_leader_exit": [member["pid"] for member in initial["owned_live"]],
            "drain_wall_seconds": (datetime.fromisoformat(cleanup["ended_at"]) -
                                   datetime.fromisoformat(cleanup["started_at"])).total_seconds(),
            "signals": len(cleanup["events"]), "conditions": comparator}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_run", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    observations = [result(args.historical_run, args.evidence / f"ipa-bench-lifecycle-normal-r{n}")
                    for n in (1, 2)]
    baseline, fixed = observations
    assert baseline["initially_alive_after_leader_exit"] == [baseline["pool_pid"]], baseline
    assert any(row["member"].get("ppid") == 1 for row in baseline["pool_observations"]), baseline
    assert not fixed["initially_alive_after_leader_exit"], fixed
    assert fixed["pool_not_observed_before_reaped_evaluator"], fixed
    assert not any(row["member"].get("ppid") == 1 for row in fixed["pool_observations"]), fixed
    failures = []
    for n in (1, 2):
        path = args.evidence / f"ipa-bench-lifecycle-failure-r{n}"
        status = read(path / "terminal-query.json")
        (stage,) = [row for row in rows(path / "output/queue.jsonl") if row["event"] == "exit"]
        assert status["status"] == "FAILED" and status["exit_code"] == stage["returncode"] == 1
        assert status["cleanup_verified"] and not status["cleanup"]["events"]
        assert "No CUDA GPUs are available" in (path / "output/evaluate.log").read_text()
        failures.append({"job_id": status["job_id"], "status": status["status"], "returncode": 1,
                         "clean": True, "intentional_failure": "CUDA hidden from evaluator child"})
    print(json.dumps({"normal": observations, "failure_propagation": failures}, indent=2))


if __name__ == "__main__":
    main()
