"""Adopt the persisted scope after the legacy campaign reaches committed boundaries."""
import argparse
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import signal
import sys
import time

from .formal_dispatch import (
    Queue, append, atomic, gpu_snapshot, main as dispatch_main, marked_members, read, utc,
)
from .formal_handoff import (
    check_original_members, current, finish_old_runner, freeze, interrupted, last_row,
    runner_signal, waiting_boundary, zombie_exit,
)
from .formal_matrix import HERE
from .formal_scope import allows, read_scope
from .formal_server import CAMPAIGN, JOB_ROOT


def approaching(queue, allowed_llama):
    statuses = queue["jobs"]
    for name in allowed_llama:
        status = statuses[name]
        if status["state"] != "ACTIVE":
            return True
        path = Path(status["attempts"][-1]["path"])
        stage = read(path / "status.json", {})
        if stage.get("status") in {"WAITING_PHASE", "COMPLETE", "FAILED"}:
            return True
        if stage.get("status") != "RUNNING_PHASE":
            continue
        directory = Path(stage["stage_dir"])
        if stage["phase"] == "train":
            if last_row(directory / "updates.jsonl").get("step", 0) >= stage["step"] - 2:
                return True
        elif stage["phase"] == "validation":
            return True
        elif stage["phase"] == "evaluation":
            predictions = directory / "native" / stage["condition"] / "predictions.jsonl"
            if last_row(predictions).get("row_idx", -1) >= 24772 - 240:
                return True
    return False


def drain(campaign, jobs, frozen, runtime, log, pause_intent):
    active = {name: item["attempts"][-1] for name, item in frozen["jobs"].items()
              if item["state"] == "ACTIVE"}
    llama = {name for name in active if jobs[name]["family"] == "llama"}
    drained = {}
    deadline = time.monotonic() + 8 * 3600
    while len(drained) != len(active):
        if time.monotonic() >= deadline:
            raise TimeoutError("Active attempts did not reach committed stage boundaries")
        for name in active.keys() - drained.keys():
            attempt = active[name]
            path = Path(attempt["path"])
            if (path.parent != campaign / "jobs" / name or not path.is_dir()
                    or path.resolve() != path):
                raise ValueError(f"Unverified active attempt path for {name}")
            code = zombie_exit(attempt["process"], runtime["worker"])
            if code is None:
                if name not in llama:
                    continue
                boundary = waiting_boundary(path, attempt, name)
                if boundary is None:
                    continue
                record = {"state": "RETRY", "exit_code": None, "boundary": boundary,
                          "reason": "scope_handoff_at_committed_llama_stage"}
            else:
                if marked_members(attempt["token"]):
                    continue
                end = read(path / "result.json", {})
                if code == 0 and Queue.verified_result(jobs[name], end):
                    record = {"state": "COMPLETE", "exit_code": code,
                              "reason": "natural_exit_during_scope_handoff"}
                elif name not in llama and code == 0 and Queue.grid_paused(name, path, end):
                    record = {"state": "RETRY", "exit_code": code, "resume_step": end["step"],
                              "reason": "scope_handoff_grid_checkpoint"}
                else:
                    raise RuntimeError(f"{name} exited {code} without a verified handoff artifact")
            drained[name] = {"path": str(path), **record}
            append(log, {"event": "scope_handoff_attempt_drained", "id": name, **drained[name]})
        if llama <= drained.keys():
            intent = read(pause_intent)
            if intent is None:
                intent = {"at": utc(), "targets": sorted(active.keys() - drained.keys())}
                atomic(pause_intent, intent)
            targets = intent["targets"]
            if not set(targets) <= active.keys() - llama:
                raise ValueError("Saved handoff pause intent includes an unexpected attempt")
            for name in targets:
                attempt = active[name]
                if name not in drained and zombie_exit(attempt["process"], runtime["worker"]) is None:
                    path = Path(attempt["path"]) / "pause.request"
                    if not path.exists():
                        atomic(path, {"reason": "scope_handoff", "at": utc()})
                    append(log, {"event": "scope_handoff_grid_pause_requested", "id": name, "path": str(path)})
        if len(drained) != len(active):
            time.sleep(2)
    return drained


def handoff(commit, previous):
    plan = read(HERE / "formal_matrix.json")
    scope = read_scope(CAMPAIGN, plan)
    if scope is None or previous != scope["predecessor_job_id"]:
        raise ValueError("No persisted scope for this legacy runner")
    jobs = {job["id"]: job for job in plan["jobs"]}
    allowed_llama = [name for name, job in jobs.items() if job["family"] == "llama" and allows(scope, job)]
    queue_file = CAMPAIGN / "queue.json"
    directory = CAMPAIGN / "cutover"
    receipt = directory / "execution-scope-handoff.json"
    pause_intent = directory / "execution-scope-grid-pause.json"
    log = directory / "execution-scope-handoff.jsonl"
    previous_root = Path(JOB_ROOT) / previous
    with (directory / ".execution-scope-handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        request = read(previous_root / "request.json", {})
        if request.get("capture_version") != scope["predecessor_commit"] or request.get("job_id") != previous:
            raise ValueError("Scope handoff predecessor request identity differs")
        append(log, {"event": "scope_handoff_waiting", "previous": previous, "new_commit": commit,
                     "new_job_id": os.environ["GRID_JOB_ID"], "scope_effective_at": scope["effective_at"]})
        while True:
            runtime = read(previous_root / "status.json", {})
            queue = read(queue_file)
            if queue["job_id"] != previous or queue["commit"] != scope["predecessor_commit"]:
                raise ValueError("Legacy predecessor no longer owns the queue")
            if Queue.runner_cleanup_verified(runtime) and receipt.is_file():
                return receipt
            if runtime["status"] != "RUNNING":
                raise RuntimeError("Legacy predecessor stopped before verified drain")
            if any(item["state"] == "ACTIVE" and not allows(scope, jobs[name])
                   for name, item in queue["jobs"].items()):
                raise RuntimeError("An active deferred method requires explicit resolution")
            leader = current(runtime["worker"])
            if receipt.is_file() and leader is None:
                time.sleep(2)
                continue
            if receipt.is_file() and leader["state"] == "T":
                recorded = read(receipt)
                if (recorded["queue_sha256"] != sha256(queue_file.read_bytes()).hexdigest()
                        or recorded["execution_scope"] != scope):
                    raise ValueError("Saved scope handoff receipt differs from the frozen campaign")
                check_original_members(runtime, recorded["drained"])
                finish_old_runner(previous_root, runtime)
                return receipt
            if approaching(queue, allowed_llama):
                frozen = freeze(queue_file, runtime, log, lambda state: approaching(state, allowed_llama))
                if frozen is not None:
                    break
            time.sleep(2)
        try:
            drained = drain(CAMPAIGN, jobs, frozen, runtime, log, pause_intent)
            gpu = gpu_snapshot()
            remaining = {app["marker"] for info in gpu.values() for app in info["apps"]}
            if remaining.intersection(frozen["jobs"][name]["attempts"][-1]["token"] for name in drained):
                raise RuntimeError("A drained attempt still owns GPU memory")
            check_original_members(runtime, drained)
            payload = {"at": utc(), "previous_job_id": previous, "previous_commit": queue["commit"],
                       "queue_sha256": sha256(queue_file.read_bytes()).hexdigest(),
                       "execution_scope": scope, "drained": drained, "gpu": gpu}
            atomic(receipt, payload)
            terminal = finish_old_runner(previous_root, runtime)
            append(log, {"event": "scope_handoff_committed", "old_runner_status": terminal["status"],
                         "receipt": str(receipt)})
            return receipt
        except BaseException as error:
            append(log, {"event": "scope_handoff_error", "error": repr(error)})
            if current(runtime["worker"]) and not pause_intent.exists() and not receipt.exists():
                runner_signal(runtime["worker"], signal.SIGCONT)
                append(log, {"event": "legacy_coordinator_resumed_under_filesystem_guard"})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--previous-job", required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    receipt = handoff(args.commit, args.previous_job)
    sys.argv[1:] = ["--commit", args.commit, "--recover-from", args.previous_job,
                    "--scope-handoff-receipt", str(receipt)]
    dispatch_main()


if __name__ == "__main__":
    main()
