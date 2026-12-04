"""Formal limits and accounting for the two accepted-runner stages."""

from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

from lc_rec.beauty_history_attention.identity import require
from lc_rec.beauty_history_attention.prediction_store import read_json

PHASE_SECONDS = {
    "train": {"train": "train_seconds"},
    "evaluation": {"generate": "generation_seconds", "independent_metrics": "metrics_seconds",
                   "comparisons": "comparison_seconds"},
}
# TERM + KILL grace in the pinned Beauty runner.
RUNNER_CLEANUP_SECONDS = 5
CPU_PRODUCTS = {"independent_metrics": "metrics", "comparisons": "comparison"}
TERMINAL = {"FAILED", "WORKERS_TERMINATED", "TIMED_OUT", "INTERRUPTED", "SUPERVISOR_ERROR", "SUCCEEDED"}


def limits_at(path):
    limits = read_json(path)
    ceilings = ("train_seconds", "generation_seconds", "metrics_seconds", "comparison_seconds",
                "train_job_seconds", "evaluation_job_seconds", "chain_seconds",
                "minimum_free_bytes", "stop_below_bytes", "monitor_seconds")
    require(all(type(limits[k]) is int and limits[k] > 0 for k in ceilings), "invalid formal limits")
    require(limits["train_seconds"] < limits["train_job_seconds"] <= 96 * 3600
            and sum(limits[k] for k in PHASE_SECONDS["evaluation"].values()) < limits["evaluation_job_seconds"] <= 96 * 3600
            and limits["chain_seconds"] == limits["train_job_seconds"] + limits["evaluation_job_seconds"]
            and limits["stop_below_bytes"] < limits["minimum_free_bytes"], "inconsistent formal limits")
    return limits


def job_id(output, stage, attempt):
    return f"letter-beauty-v2-ed-{output.name}-formal-{stage}-r{attempt}"


def request_digest(value):
    # The accepted runner's canonical JSON digest.
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def clean_terminal(status):
    return (status.get("status") in TERMINAL and status.get("cleanup_verified") is True
            and all(status.get(key) is False for key in ("worker_alive", "supervisor_alive", "workgroup_live")))


def _timestamp(value):
    stamp = datetime.fromisoformat(value)
    require(stamp.tzinfo is not None, "runner timestamps must have a timezone")
    return stamp.timestamp()


def account(stage, attempt, output, limits, *, jobs, query, commit):
    """Charge runner active time once and independently cap each subprocess across attempts."""
    stage_wall = {name: 0.0 for name in PHASE_SECONDS}
    elapsed = {name: 0.0 for phases in PHASE_SECONDS.values() for name in phases}
    history = []
    prefix = f"letter-beauty-v2-ed-{output.name}-formal-"
    for name, phases in PHASE_SECONDS.items():
        pattern = f"{prefix}{name}-r*"
        locations = {}
        for path in jobs.glob(pattern):
            number = path.name.removeprefix(pattern[:-1])
            require(number.isascii() and number.isdecimal() and str(int(number)) == number and int(number) > 0,
                    f"unexpected attempt identity: {path.name}")
            locations[int(number)] = path
        expected = (set(range(1, attempt)) if name == stage else
                    set(range(1, max(locations, default=0) + 1)))
        require(expected <= locations.keys() <= (expected | ({attempt} if name == stage else set())),
                f"attempt history is not consecutive: {name}")
        require(stage != "train" or name != "evaluation" or not locations,
                "cannot restart training after evaluation was accepted")
        for index in sorted(expected):
            path = locations[index]
            status = query(path)
            spec = read_json(path / "request.json")
            require(status["job_id"] == spec["job_id"] == job_id(output, name, index)
                    and spec["capture_version"] == commit and spec["argv"][spec["argv"].index("--output") + 1] == str(output)
                    and status["request_sha256"] == request_digest(spec) and clean_terminal(status),
                    f"prior attempt identity or terminal process group is unverified: {name} r{index}")
            started = _timestamp(status.get("started_at") or status["received_at"])
            ended = _timestamp(status["ended_at"])
            require(ended >= started, "invalid runner accounting timestamps")
            stage_wall[name] += ended - started
            history.append(dict(stage=name, attempt=index, job_id=status["job_id"],
                                status=status["status"], wall_seconds=ended - started,
                                request_sha256=status["request_sha256"]))
            local = output / f"pipeline-{name}-attempt-{index}"
            for phase in phases:
                path = local / f"{phase}.json"
                if not path.exists():
                    continue  # No child starts until its record is atomically persisted.
                record = read_json(path)
                launched = record["utc"]
                require(record.get("job_id") == status["job_id"] and started <= launched <= ended,
                        f"phase timing lies outside its owning attempt: {path}")
                total = record.get("elapsed")
                if total is None:  # Supervisor terminated the worker before the final journal write.
                    total = ended - launched
                require(math.isfinite(total) and total >= 0, f"invalid phase duration: {path}")
                elapsed[phase] += total

    remaining = min(limits[f"{stage}_job_seconds"] - math.ceil(stage_wall[stage]),
                    limits["chain_seconds"] - math.ceil(sum(stage_wall.values())))
    phase_remaining = {phase: max(0, limits[key] - math.ceil(elapsed[phase]))
                       for phase, key in PHASE_SECONDS[stage].items()}
    needed = []
    if stage == "train":
        if not (output / "training/complete.json").is_file():
            needed.append("train")
    else:
        if not (output / "generation/final/completion.json").is_file():
            needed.append("generate")
        needed.extend(phase for phase, directory in CPU_PRODUCTS.items()
                      if not (output / directory / "completion.json").is_file())
    cpu_reserve = sum(phase_remaining[phase] for phase in needed if phase in CPU_PRODUCTS)
    require(remaining > cpu_reserve + RUNNER_CLEANUP_SECONDS
            and all(phase_remaining[phase] > 0 for phase in needed),
            f"formal cumulative budget exhausted or insufficient for remaining phases: {stage}")
    return dict(timeout_seconds=remaining, phase_seconds=phase_remaining, prior_attempts=history,
                prior_phase_seconds=elapsed, prior_stage_wall_seconds=stage_wall, cpu_reserve_seconds=cpu_reserve)
