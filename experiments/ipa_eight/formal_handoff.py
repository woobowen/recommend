"""Transfer the active 73-cell campaign at committed worker boundaries."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sys
import time

from experiments.experiment_e.server import JOB_ROOT
from .formal_dispatch import (
    DISK_START_GIB, GIB, append, atomic, gpu_snapshot, main as dispatch_main,
    marked_members, proc_identity, read, utc,
)
from .formal_matrix import HERE, build
from .formal_server import CAMPAIGN, FORMAL_ID

ORIGINAL = "e73fd021ef48fcf033692c18a43312c65c304713"
PU = "llama-letter-instruments-a0-42-pu"
BOOT_ID = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
POLL_SECONDS = 2
DRAIN_SECONDS = 3600


def current(saved):
    try:
        ident = proc_identity(saved["pid"])
    except (FileNotFoundError, ProcessLookupError):
        return None
    if (str(ident["start_ticks"]) != str(saved["start_ticks"]) or
            ident["uid"] != saved["uid"] or ident["uid"] != os.getuid() or
            saved.get("boot_id", BOOT_ID) != BOOT_ID):
        return None
    return ident


def runner_signal(saved, signum):
    fd = os.pidfd_open(saved["pid"])
    try:
        command = (Path("/proc") / str(saved["pid"]) / "cmdline").read_bytes().rstrip(b"\0")
        if not current(saved) or command.decode().split("\0") != saved["argv"]:
            raise RuntimeError("Original runner process identity changed")
        signal.pidfd_send_signal(fd, signum)
    finally:
        os.close(fd)


def zombie_exit(saved, leader):
    ident = current(saved)
    if ident is None:
        raise RuntimeError("Original worker vanished before its wait status could be saved")
    if ident["ppid"] != leader["pid"] or ident["session"] != leader["pid"]:
        raise RuntimeError("Original worker is outside the stopped coordinator's session")
    if ident["state"] != "Z":
        return None
    stat = (Path("/proc") / str(ident["pid"]) / "stat").read_text().rsplit(")", 1)[1].split()
    return os.waitstatus_to_exitcode(int(stat[49]))


def last_row(path):
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, os.SEEK_END)
            offset = max(0, size - 65536)
            stream.seek(offset)
            rows = stream.read(size - offset).splitlines(keepends=True)
        complete = [row for row in rows[bool(offset):] if row.endswith(b"\n")]
        return json.loads(complete[-1]) if complete else {}
    except FileNotFoundError:
        return {}


def waiting_boundary(path, attempt, name=PU):
    state = read(path / "status.json", {})
    gate = read(path / "phase_request.json", {})
    ack = read(path / "phase_admit.json", {})
    if not (state.get("status") == "WAITING_PHASE" and gate.get("token") and
            state.get("token") == gate["token"] and ack.get("token") != gate["token"]):
        return None
    pipeline = read(path / "pipeline.json", {})
    if pipeline.get("job_id") != name or pipeline.get("config_sha256") != gate.get("config_sha256"):
        raise RuntimeError("LLaMA pipeline identity does not match the waiting phase")
    stages = pipeline["stages"]
    phase, step, condition = gate["phase"], gate["step"], gate["condition"]
    required = []
    if phase == "validation":
        required.append(f"train-{step:06d}")
    elif phase == "train" and step > 64:
        required.append(f"validation-{step-64:06d}")
    elif phase == "evaluation":
        required.append("validation-000384")
        for prior in ("Normal", "S2", "S3a", "S3b", "S4"):
            if prior == condition:
                break
            required.append(f"evaluation-{step:06d}-{prior}")
    if not set(required).issubset(stages):
        raise RuntimeError("A prior LLaMA stage has no durable receipt")
    checkpoint = stages.get(f"train-{step:06d}", {}).get("checkpoint")
    if checkpoint and Path(checkpoint["file"]).stat().st_size != checkpoint["bytes"]:
        raise RuntimeError("LLaMA boundary checkpoint size differs from its receipt")
    members = marked_members(attempt["token"])
    if {(item["pid"], item["start_ticks"]) for item in members} != {
            (attempt["process"]["pid"], attempt["process"]["start_ticks"])}:
        return None
    return {"path": str(path), "gate": gate, "previous_ack": ack,
            "pipeline_sha256": sha256((path / "pipeline.json").read_bytes()).hexdigest(),
            "committed_stages": list(stages), "live_idle_wrapper": members[0]}


def approach_boundary(queue):
    pu = queue["jobs"][PU]
    if pu["state"] in {"COMPLETE", "FAILED", "RETRY", "PENDING"}:
        return True
    if pu["state"] != "ACTIVE":
        return False
    out = Path(pu["attempts"][-1]["path"])
    state = read(out / "status.json", {})
    if state.get("status") in {"WAITING_PHASE", "COMPLETE", "FAILED"}:
        return True
    if state.get("status") != "RUNNING_PHASE":
        return False
    directory = Path(state["stage_dir"])
    phase = state["phase"]
    if phase == "train":
        return last_row(directory / "updates.jsonl").get("step", 0) >= state["step"] - 3
    if phase == "validation":
        return True
    if phase == "evaluation":
        predictions = directory / "native" / state["condition"] / "predictions.jsonl"
        return last_row(predictions).get("row_idx", -1) >= 24772 - 240
    return False


def freeze(queue_file, runtime, log, boundary_ready=approach_boundary):
    old = runtime["worker"]
    runner_signal(old, signal.SIGSTOP)
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            ident = current(old)
            if ident and ident["state"] == "T":
                state = read(queue_file)
                if (state["coordinator"]["pid"] != old["pid"] or
                        str(state["coordinator"]["start_ticks"]) != str(old["start_ticks"])):
                    raise RuntimeError("Queue belongs to a different coordinator")
                if any(record["state"] == "CLAIMED" for record in state["jobs"].values()):
                    break
                if any(current(record["attempts"][-1]["process"]) is None
                       for record in state["jobs"].values() if record["state"] == "ACTIVE"):
                    break
                if not boundary_ready(state):
                    break
                append(log, {"event": "original_dispatch_frozen", "process": ident})
                return state
            time.sleep(0.1)
    except BaseException:
        runner_signal(old, signal.SIGCONT)
        raise
    runner_signal(old, signal.SIGCONT)
    return None


def drain(campaign, queue, runtime, log, pause_intent):
    active = {name: item["attempts"][-1] for name, item in queue["jobs"].items()
              if item["state"] == "ACTIVE"}
    drained = {}
    leader = runtime["worker"]
    deadline = time.monotonic() + DRAIN_SECONDS
    pause_issued = False
    while len(drained) != len(active):
        if time.monotonic() >= deadline:
            raise TimeoutError("Original attempts did not enter a safe transition boundary")
        for name, attempt in active.items():
            if name in drained:
                continue
            path = Path(attempt["path"])
            if path.parent != campaign / "jobs" / name or not path.is_dir():
                raise RuntimeError("Original attempt path is outside the campaign")
            exit_code = zombie_exit(attempt["process"], leader)
            if exit_code is None:
                if name == PU:
                    boundary = waiting_boundary(path, attempt)
                    if boundary:
                        drained[name] = {"state": "RETRY", "exit_code": None,
                                         "reason": "coordinator_handoff_at_llama_stage_gate",
                                         "boundary": boundary, "path": str(path)}
                        append(log, {"event": "original_attempt_drained", "id": name, **drained[name]})
                continue
            if marked_members(attempt["token"]):
                continue
            result = read(path / "result.json", {})
            if result.get("status") == "COMPLETE" and result.get("id") == name and exit_code == 0:
                status = {"state": "COMPLETE", "exit_code": exit_code,
                          "reason": "natural_exit_during_handoff", "path": str(path)}
            elif (name != PU and result.get("status") == "PAUSED" and result.get("id") == name
                    and exit_code == 0 and Path(result["checkpoint"]) == path / "last.pt"
                    and (path / "last.pt").stat().st_size > 0):
                status = {"state": "RETRY", "exit_code": exit_code,
                          "reason": "coordinator_handoff_grid_safe_checkpoint", "path": str(path),
                          "resume_step": result["step"]}
            else:
                raise RuntimeError(f"{name} exit {exit_code} lacked a verified result or pause checkpoint")
            drained[name] = status
            append(log, {"event": "original_attempt_drained", "id": name, **status})
        if (PU not in active or PU in drained) and not pause_issued:
            targets = [(name, attempt) for name, attempt in active.items() if name not in drained]
            if targets:
                atomic(pause_intent, {"at": utc(), "targets": [name for name, _ in targets]})
            for name, attempt in targets:
                if zombie_exit(attempt["process"], leader) is None:
                    pause = Path(attempt["path"]) / "pause.request"
                    if not pause.exists():
                        atomic(pause, {"reason": "coordinator_handoff", "at": utc()})
                    append(log, {"event": "handoff_grid_pause_requested", "id": name, "path": str(pause)})
            pause_issued = True
        if len(drained) != len(active):
            time.sleep(POLL_SECONDS)
    return drained


def check_original_members(runtime, drained):
    leader = runtime["worker"]["pid"]
    permitted = {leader}
    permitted.update(record["boundary"]["live_idle_wrapper"]["pid"]
                     for record in drained.values() if "boundary" in record)
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            identity = proc_identity(int(entry.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if identity["session"] == leader and identity["state"] != "Z" and identity["pid"] not in permitted:
            raise RuntimeError(f"Unexpected live original workgroup member {identity}")


def finish_old_runner(old_root, runtime):
    if runtime["status"] != "RUNNING":
        return runtime
    before = read(old_root / "status.json")
    if before["status"] != "RUNNING" or before["supervisor"] != runtime["supervisor"]:
        raise RuntimeError("Original supervisor changed during drain")
    runner_signal(runtime["supervisor"], signal.SIGTERM)
    end = time.monotonic() + 90
    while time.monotonic() < end:
        terminal = read(old_root / "status.json")
        if terminal["status"] == "INTERRUPTED" and terminal.get("cleanup", {}).get("verified"):
            return terminal
        if terminal["status"] != "RUNNING":
            raise RuntimeError(f"Unexpected original runner terminal state {terminal['status']}")
        time.sleep(1)
    raise TimeoutError("Original runner did not confirm its cleanup")


def verified_cleanup(runtime):
    cleanup = runtime.get("cleanup", {})
    return (runtime.get("worker_may_be_live") is False and cleanup.get("verified") is True
            and cleanup.get("last_observation", {}).get("verified_empty") is True)


def handoff(commit, receipt, previous_handoff=None):
    old_root = Path(JOB_ROOT) / FORMAL_ID
    queue_file = CAMPAIGN / "queue.json"
    directory = receipt.parent
    directory.mkdir(mode=0o700, exist_ok=True)
    log = directory / "handoff-events.jsonl"
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if receipt.exists():
            raise FileExistsError("Handoff already committed")
        if previous_handoff:
            previous_root = Path(JOB_ROOT) / previous_handoff
            prior_request = read(previous_root / "request.json", {})
            prior_status = read(previous_root / "status.json", {})
            if (prior_request.get("capture_version") != commit
                    or prior_request.get("job_id") != previous_handoff
                    or "experiments.ipa_eight.formal_handoff" not in prior_request.get("argv", [])
                    or not verified_cleanup(prior_status)):
                raise ValueError("Previous handoff runner has not proven its workgroup empty")
        elif log.exists():
            raise FileExistsError("A pending handoff must use its verified predecessor job")
        matrix_path = CAMPAIGN / "matrix.json"
        original_matrix = matrix_path.read_bytes()
        new_matrix = build()
        if json.loads(original_matrix) == new_matrix:
            original_matrix = (directory / "original-matrix.json").read_bytes()
        if (read(HERE / "formal_matrix.json") != new_matrix
                or json.loads(original_matrix)["jobs"] != new_matrix["jobs"][:73]):
            raise RuntimeError("Original matrix differs from the inherited portion of the new matrix")
        space = os.statvfs(CAMPAIGN)
        if space.f_bavail * space.f_frsize < DISK_START_GIB * GIB:
            raise RuntimeError("Insufficient output capacity for the expanded campaign")
        request = read(old_root / "request.json")
        if request["job_id"] != FORMAL_ID or request["capture_version"] != ORIGINAL:
            raise RuntimeError("Original request identity differs from the approved migration")
        pause_intent = directory / "pause-intent.json"
        ready_path = directory / "transition-ready.json"
        append(log, {"event": "handoff_waiting_for_original_llama_stage_boundary", "new_commit": commit})
        frozen = None
        drained = {}
        while frozen is None:
            runtime = read(old_root / "status.json")
            queue = read(queue_file)
            if queue["job_id"] != FORMAL_ID or queue["commit"] != ORIGINAL:
                raise RuntimeError("Original queue identity differs")
            if runtime["status"] != "RUNNING":
                if (previous_handoff and runtime["status"] == "INTERRUPTED" and verified_cleanup(runtime)
                        and ready_path.is_file() and (directory / "drained.json").is_file()):
                    drained = read(directory / "drained.json")
                    frozen = queue
                    break
                natural_end = (
                    runtime["status"] in {"SUCCEEDED", "FAILED"} and runtime.get("cleanup", {}).get("verified")
                    and queue.get("outcome") in {"COMPLETE", "BLOCKED"}
                    and not any(item["state"] in {"CLAIMED", "ACTIVE"} for item in queue["jobs"].values())
                )
                if not natural_end:
                    raise RuntimeError("Original runner exited outside a recognized completed queue state")
                frozen = queue
            elif approach_boundary(queue):
                frozen = freeze(queue_file, runtime, log)
            if frozen is None:
                time.sleep(10)
        try:
            if runtime["status"] == "RUNNING":
                drained = drain(CAMPAIGN, frozen, runtime, log, pause_intent)
                atomic(directory / "drained.json", drained)
                gpu = gpu_snapshot()
                remaining = {app["marker"] for info in gpu.values() for app in info["apps"]}
                if remaining.intersection(item["attempts"][-1]["token"] for item in frozen["jobs"].values()
                                          if item["state"] == "ACTIVE"):
                    raise RuntimeError("An original attempt still owns GPU memory after drain")
                check_original_members(runtime, drained)
                atomic(ready_path, {"at": utc(), "gpu": gpu, "old_runner": runtime})
            terminal = finish_old_runner(old_root, runtime)
            payload = {"schema": 1, "original_commit": ORIGINAL, "original_job_id": FORMAL_ID,
                       "new_job_id": os.environ["GRID_JOB_ID"], "new_commit": commit, "at": utc(),
                       "cleanup_verified": True, "old_queue_sha256": sha256(queue_file.read_bytes()).hexdigest(),
                       "old_matrix_sha256": sha256(original_matrix).hexdigest(), "drained": drained,
                       "old_runner_terminal": terminal}
            atomic(receipt, payload)
            append(log, {"event": "handoff_committed", "receipt": str(receipt)})
        except BaseException as error:
            append(log, {"event": "handoff_error", "error": repr(error)})
            # The old coordinator does not understand externally issued pause
            # requests. Once any are planned, retain the stopped, recorded state.
            if (runtime["status"] == "RUNNING" and current(runtime["worker"])
                    and not pause_intent.exists() and not ready_path.exists()):
                runner_signal(runtime["worker"], signal.SIGCONT)
                append(log, {"event": "original_dispatch_resumed_after_pre_drain_error"})
            raise


def interrupted(signum, _frame):
    raise InterruptedError(f"handoff interrupted by signal {signum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--migration-receipt", type=Path, required=True)
    parser.add_argument("--previous-handoff")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    if args.previous_handoff and (
            not args.previous_handoff.startswith("ipa-formal-") or
            Path(args.previous_handoff).name != args.previous_handoff or
            args.previous_handoff == os.environ["GRID_JOB_ID"]):
        parser.error("handoff recovery requires a distinct predecessor runner")
    handoff(args.commit, args.migration_receipt, args.previous_handoff)
    sys.argv[1:] = ["--commit", args.commit, "--migrate-from", ORIGINAL,
                    "--migration-receipt", str(args.migration_receipt)]
    dispatch_main()


if __name__ == "__main__":
    main()
