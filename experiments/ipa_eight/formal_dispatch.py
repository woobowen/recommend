"""Run the fixed IPA formal queue inside the existing detached workgroup."""
import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import uuid

from .benchmark_coordinator import host_counters, proc_identity, proc_usage
from .config import CONDITIONS, units
from .formal_llama import MIN_FREE_MIB
from .formal_matrix import FRAMEWORKS, HERE, build
from .formal_scope import MATRIX_GUARD, allows, read_scope
from .run_queue import DATA, LOCKS, worker_env

GPU0 = "GPU-dfff0e95-1db6-e2f4-3431-55bb852fa0ae"
GPU1 = "GPU-59cac3bd-3645-668b-79c8-839e0d878893"
DEVICES = (GPU0, GPU1)
GRID_PREFLIGHT = "grid-formal-gpu-regression"
POLL_SECONDS = 20
QUIET_SECONDS = 90
GRID_MIB = 1472
FREE_MIB = 256
LIVE_BF16_FREE_MIB = 128
SHARED_FREE_MIB = 4096
GIB = 1024 ** 3
LLAMA_LOAD_HOST_GIB = 32  # Existing 16 GiB host floor plus one 7B BF16 model load.
GRID_LIMIT_SECONDS = 16 * 3600
OUTER_SECONDS = 21 * 24 * 3600
DISK_START_GIB = 256
DISK_STOP_GIB = 64
MARKER = "IPA_FORMAL_ATTEMPT"


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def atomic(path, payload):
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def append(path, entry):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"at": utc(), **entry}, allow_nan=False) + "\n")


def smi(query):
    data = subprocess.check_output(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                                   text=True, timeout=8)
    return [[cell.strip() for cell in row] for row in csv.reader(data.splitlines()) if row]


def marker(pid):
    process = Path("/proc") / str(pid)
    try:
        if process.stat().st_uid != os.getuid():
            return None
        values = (process / "environ").read_bytes().split(b"\x00")
    except (OSError, ProcessLookupError):
        return None
    prefix = MARKER.encode() + b"="
    return next((value[len(prefix):].decode("ascii") for value in values
                 if value.startswith(prefix)), None)


def gpu_snapshot():
    devices = {
        gpu: {"total": int(total), "used": int(used), "free": int(free), "util": int(util),
              "index": int(index), "apps": []}
        for index, gpu, total, used, free, util in
        smi("--query-gpu=index,uuid,memory.total,memory.used,memory.free,utilization.gpu")
        if gpu in DEVICES
    }
    if set(devices) != set(DEVICES) or [devices[g]["index"] for g in DEVICES] != [0, 1]:
        raise RuntimeError("GPU identity changed")
    for gpu, raw_pid, used in smi("--query-compute-apps=gpu_uuid,pid,used_gpu_memory"):
        if gpu in devices:
            pid = int(raw_pid)
            try:
                identity = proc_identity(pid)
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                identity = {}
            devices[gpu]["apps"].append({
                "pid": pid, "used": int(used), "uid": identity.get("uid"),
                "start_ticks": identity.get("start_ticks"), "marker": marker(pid),
                "ppid": identity.get("ppid"), "pgid": identity.get("pgid"),
                "session": identity.get("session"),
            })
    return devices


def lease_gpu(gpu):
    path = LOCKS / f"{gpu}.lock"
    lease = os.fdopen(os.open(path, os.O_RDWR | os.O_NOFOLLOW), "r+")
    try:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lease.close()
        return None
    current = path.stat()
    opened = os.fstat(lease.fileno())
    if (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
        lease.close()
        raise RuntimeError(f"Canonical device lock changed inode: {path}")
    return lease


def authorize_gpu0_share(output, job_id):
    import pwd

    state = read(output / "queue.json", {})
    if state.get("job_id") != job_id or state.get("outcome"):
        raise ValueError("No active campaign with this job identity")
    uid = pwd.getpwnam("yychen").pw_uid
    permit = {"schema": 1, "job_id": job_id, "gpu": GPU0, "external_uid": uid,
              "scope": "grid_only", "confirmed_at": utc(), "authorizing_operator_uid": os.getuid()}
    path = output / "gpu0-grid-share.json"
    with (output / ".gpu0-grid-share.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if path.exists():
            raise FileExistsError("A GPU0 sharing record already exists")
        atomic(path, permit)
    return permit


def marked_members(token):
    members = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal() or marker(int(entry.name)) != token:
            continue
        try:
            ident = proc_identity(int(entry.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if ident["uid"] == os.getuid() and ident["state"] != "Z":
            members.append(ident)
    return members


def signal_members(token, members, sig):
    for member in members:
        pid = member["pid"]
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            current = proc_identity(pid)
            if current["start_ticks"] == member["start_ticks"] and marker(pid) == token:
                signal.pidfd_send_signal(fd, sig)
        except (ProcessLookupError, FileNotFoundError):
            pass
        finally:
            os.close(fd)


@dataclass
class Child:
    job: dict
    device: str
    out: Path
    process: subprocess.Popen
    identity: dict
    token: str
    started: float
    pause_reason: str | None = None
    phase_request: dict | None = None
    phase_samples: list = field(default_factory=list)

    @property
    def pid(self):
        return self.process.pid


@dataclass
class Device:
    lease: object = None
    quiet_since: float | None = None
    observed: dict = field(default_factory=dict)
    external: list = field(default_factory=list)
    external_groups: dict = field(default_factory=dict)
    owned: dict = field(default_factory=dict)
    cooldown: float = 0
    grid_mib: int = GRID_MIB
    llama_extra_mib: int = 0
    previous_reason: str | None = None


class Queue:
    """Single writer for the matrix, attempts and physical GPU leases."""

    def __init__(self, plan, output, commit, interval, shared_uid, *, require_gpu_regression=False,
                 inherit=None, recover=None, scope_handoff=None):
        self.plan = plan
        self.jobs = {job["id"]: job for job in plan["jobs"]}
        self.output, self.commit, self.interval = output, commit, interval
        self.shared_uid = shared_uid
        self.inventory = units()
        self.children = {}
        self.devices = {gpu: Device() for gpu in DEVICES}
        self.resources_safe = True
        self.host_available_bytes = 0
        self.started = utc()
        self.stop_signal = None
        self.scope = read_scope(output, plan)
        self.state = {
            "schema": 1, "commit": commit, "job_id": os.environ.get("GRID_JOB_ID"),
            "started_at": self.started, "coordinator": proc_identity(os.getpid()),
            "grid_share_gpu0_uid": shared_uid, "jobs": {
                name: {"state": "PENDING", "attempts": [], "source_commit": commit,
                       "source_release": str(HERE.parents[1])} for name in self.jobs
            }, "grid_preflight": {"status": "PENDING" if require_gpu_regression else "FIXTURE_SUPPLIED"},
        }
        if inherit is not None:
            self.inherit(inherit)
        elif recover is not None:
            self.recover(recover, scope_handoff)
        elif (output / "queue.json").exists() or (output / "matrix.json").exists():
            raise RuntimeError("Existing queue; inspect previous attempts before any recovery")
        self.state["execution_scope"] = self.scope
        for name, status in self.state["jobs"].items():
            status["dispatch_eligibility"] = "ALLOWED" if allows(self.scope, self.jobs[name]) else "DEFERRED"
        atomic(output / "matrix.json", {**plan, **MATRIX_GUARD} if self.scope else plan)
        atomic(output / "queue.json", self.state)

    def inherit(self, receipt):
        """Import the original campaign only after its runner verified cleanup."""
        files = {}
        for filename, field in (("queue.json", "old_queue_sha256"),
                                ("matrix.json", "old_matrix_sha256")):
            path = self.output / filename
            raw = path.read_bytes()
            # Matrix replacement precedes the queue activation. An interrupted
            # cutover at that point still has the unchanged original queue.
            if filename == "matrix.json" and json.loads(raw) == self.plan:
                raw = (self.output / "cutover" / "original-matrix.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != receipt[field]:
                raise ValueError(f"Original {filename} changed after verified drain")
            files[filename] = raw
        old = json.loads(files["queue.json"])
        old_matrix = json.loads(files["matrix.json"])
        old_commit = receipt["original_commit"]
        old_job = receipt["original_job_id"]
        terminal = receipt["old_runner_terminal"]
        if (receipt["schema"] != 1 or receipt["cleanup_verified"] is not True
                or old["job_id"] != old_job or old["commit"] != old_commit
                or receipt.get("new_job_id") != self.state["job_id"]
                or receipt.get("new_commit") != self.commit
                or terminal.get("job_id") != old_job
                or terminal.get("status") not in {"INTERRUPTED", "SUCCEEDED", "FAILED"}
                or not self.runner_cleanup_verified(terminal)
                or not re.fullmatch(r"[0-9a-f]{40}", old_commit) or old_commit == self.commit):
            raise ValueError("Migration input belongs to a different campaign")
        if (len(old_matrix["jobs"]) != 73 or self.plan["jobs"][:73] != old_matrix["jobs"]
                or set(old["jobs"]) != {item["id"] for item in old_matrix["jobs"]}):
            raise ValueError("Original 73 cells do not match the expanded matrix")
        if old["grid_preflight"]["status"] != "PASSED":
            raise ValueError("Missing previously verified formal GRID preflight")
        active = {name for name, status in old["jobs"].items()
                  if status["state"] in {"ACTIVE", "CLAIMED"}}
        if active != set(receipt["drained"]):
            raise ValueError("Drain receipt does not cover all and only active original attempts")
        old_release = (DATA / "releases" / old_commit).resolve(strict=True)
        if not (old_release / "experiments/ipa_eight/formal_dispatch.py").is_file():
            raise ValueError("Original immutable worker source is unavailable")
        for name, status in old["jobs"].items():
            if name in active:
                record = receipt["drained"][name]
                attempt = status["attempts"][-1]
                path = Path(attempt["path"])
                if (path.parent.resolve() != (self.output / "jobs" / name).resolve()
                        or marked_members(attempt["token"])):
                    raise ValueError(f"Unverified original attempt identity or live worker for {name}")
                self.verify_drained_attempt(name, attempt, record)
                attempt.update(migration_observation=record, exit_code=record["exit_code"])
                status.update(state=record["state"], reason=record["reason"])
            if self.jobs[name]["family"] == "llama" and status["attempts"]:
                first = sorted(Path(status["attempts"][0]["path"]).glob("stages/train-*/launch.json"))
                if first:
                    self.record_first_start(status, read(first[0]), emit=False)
                if status["state"] == "RETRY":
                    status["retry_gpu"] = status["attempts"][-1]["gpu"]
            status.update(source_commit=old_commit, source_release=str(old_release))
            self.state["jobs"][name] = status
        self.shared_uid = old["grid_share_gpu0_uid"]
        self.state.update(grid_preflight=old["grid_preflight"], grid_share_gpu0_uid=self.shared_uid,
                          previous_job_id=old_job, migration=receipt)
        history = self.output / "cutover"
        history.mkdir(exist_ok=True)
        for filename, original in files.items():
            saved = history / f"original-{filename}"
            if saved.is_file():
                if saved.read_bytes() != original:
                    raise ValueError(f"Inconsistent original snapshot {saved}")
                continue
            with saved.open("xb") as stream:
                stream.write(original)
                stream.flush()
                os.fsync(stream.fileno())

    def verify_drained_attempt(self, name, attempt, record):
        path = Path(attempt["path"])
        end = read(path / "result.json", {})
        code = record["exit_code"]
        state = record["state"]
        if state == "COMPLETE":
            valid = (code == 0 and self.verified_result(self.jobs[name], end)
                     and (self.jobs[name]["family"] == "grid" or
                          end.get("source_commit") == attempt.get("source_commit")))
        elif state == "RETRY" and self.jobs[name]["family"] == "grid":
            valid = code == 0 and self.grid_paused(name, path, end)
        elif state == "RETRY":
            gate = read(path / "phase_request.json", {})
            status = read(path / "status.json", {})
            ack = read(path / "phase_admit.json", {})
            pipeline = read(path / "pipeline.json", {})
            valid = (not end and pipeline.get("job_id") == name
                     and status.get("status") == "WAITING_PHASE" and gate.get("job_id") == name
                     and gate["token"] == status.get("token") and gate["token"] != ack.get("token")
                     and pipeline.get("config_sha256") == gate.get("config_sha256")
                     and self.llama_boundary_committed(gate, pipeline.get("stages", {})))
        else:
            valid = state == "FAILED" and type(code) is int and code != 0
        if not valid:
            raise ValueError(f"Original {name} lacks a verified {state} drain boundary")

    @staticmethod
    def llama_boundary_committed(gate, stages):
        step = gate["step"]
        phase = gate["phase"]
        if phase == "train":
            return step == 64 or f"validation-{step - 64:06d}" in stages
        if phase == "validation":
            return f"train-{step:06d}" in stages
        if phase == "evaluation" and gate["condition"] in CONDITIONS:
            index = CONDITIONS.index(gate["condition"])
            return ("validation-000384" in stages and all(
                f"evaluation-{step:06d}-{name}" in stages for name in CONDITIONS[:index]))
        return False

    def recover(self, previous, scope_handoff=None):
        """Recover after the detached runner proves its former workgroup is empty."""
        parent_status = read(previous / "status.json", {})
        if not self.runner_cleanup_verified(parent_status):
            raise ValueError("Previous runner has not verified an empty workgroup")
        previous_request = read(previous / "request.json", {})
        queue_path = self.output / "queue.json"
        raw = queue_path.read_bytes()
        state = json.loads(raw)
        previous_commit = state["commit"]
        if (previous_request.get("job_id") != previous.name
                or previous_request.get("capture_version") != previous_commit):
            raise ValueError("Previous runner request identity differs")
        matrix = read(self.output / "matrix.json")
        expected_matrix = {**self.plan, **MATRIX_GUARD} if self.scope else self.plan
        previous_revision = (state.get("execution_scope") or {}).get("revision", 0)
        if (state["job_id"] != previous.name or matrix != expected_matrix
                or set(state["jobs"]) != set(self.jobs) or state.get("outcome") == "COMPLETE"
                or (state.get("outcome") == "COMPLETE_WITH_DEFERRED" and
                    (self.scope is None or self.scope["revision"] <= previous_revision))):
            raise ValueError("Previous runner does not own a recoverable expanded queue")
        if state["grid_preflight"]["status"] not in {"PASSED", "FAILED"}:
            raise ValueError("Recovery of an incomplete GPU preflight requires explicit review")
        if self.scope is None and (previous_commit != self.commit or previous_revision):
            raise ValueError("A different coordinator release requires a persisted execution scope")
        if self.scope is not None and (
            self.scope["revision"] < previous_revision or
            (self.scope["revision"] == previous_revision and self.scope != state["execution_scope"])
        ):
            raise ValueError("Recovered coordinator cannot restore an older or changed scope revision")
        if self.scope and previous_revision == 0 and (
            previous.name != self.scope["predecessor_job_id"]
            or previous_commit != self.scope["predecessor_commit"]
        ):
            raise ValueError("Scoped migration names a different legacy predecessor")
        active = {name for name, status in state["jobs"].items()
                  if status["state"] in {"ACTIVE", "CLAIMED"}}
        if scope_handoff is not None:
            if (self.scope is None or scope_handoff["previous_job_id"] != previous.name
                    or scope_handoff["previous_commit"] != previous_commit
                    or scope_handoff["queue_sha256"] != hashlib.sha256(raw).hexdigest()
                    or scope_handoff["execution_scope"] != self.scope
                    or set(scope_handoff["drained"]) != active):
                raise ValueError("Scope handoff receipt does not match the drained queue")
        patch = {}
        for name, status in state["jobs"].items():
            if name not in active:
                continue
            if scope_handoff is None:
                patch[name] = self.recover_attempt(name, status)
                continue
            attempt = status["attempts"][-1]
            record = scope_handoff["drained"][name]
            path = Path(attempt["path"])
            if (path.parent != self.output / "jobs" / name or
                    record["path"] != str(path) or marked_members(attempt["token"])):
                raise ValueError(f"Unverified drained attempt identity for {name}")
            self.verify_drained_attempt(name, attempt, record)
            if "boundary" in record and hashlib.sha256((path / "pipeline.json").read_bytes()).hexdigest() != (
                    record["boundary"]["pipeline_sha256"]):
                raise ValueError(f"Committed pipeline changed after drain for {name}")
            patch[name] = {**record, "resume_from": str(path) if record["state"] == "RETRY" else None}
        snapshot = self.output / "cutover" / f"recovery-from-{previous.name}.json"
        snapshot.parent.mkdir(exist_ok=True)
        if snapshot.exists():
            if snapshot.read_bytes() != raw:
                raise ValueError("Prior queue snapshot differs from retained recovery evidence")
        else:
            with snapshot.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        self.shared_uid = state["grid_share_gpu0_uid"]
        for name, resolved in patch.items():
            status = state["jobs"][name]
            attempt = status["attempts"][-1]
            attempt["recovery_observation"] = resolved
            if scope_handoff is not None:
                attempt["exit_code"] = resolved["exit_code"]
                attempt["ended_at"] = scope_handoff["at"]
            status.update(state=resolved["state"], reason=resolved["reason"])
            if resolved["state"] == "RETRY":
                status["resume_from"] = resolved["resume_from"]
                if self.jobs[name]["family"] == "llama":
                    status["retry_gpu"] = attempt["gpu"]
        if self.scope and previous_revision == 0:
            self.reconcile_legacy_guard_denials(state)
        state.pop("outcome", None)
        state.pop("ended_at", None)
        state.update(job_id=self.state["job_id"], coordinator=self.state["coordinator"],
                     commit=self.commit,
                     restarted_at=self.started,
                     recovery={"previous_job_id": previous.name, "snapshot": str(snapshot),
                               "snapshot_sha256": hashlib.sha256(raw).hexdigest(), "attempts": patch})
        self.state = state

    def reconcile_legacy_guard_denials(self, state):
        for name, guard in self.scope["initial_legacy_launch_guards"].items():
            status = state["jobs"][name]
            if status["state"] != "FAILED" or status.get("reason") != "spawn_failed":
                continue
            attempt = status["attempts"][-1]
            root = self.output / "jobs" / name
            info = root.lstat()
            if (info.st_ino == guard["inode"] and info.st_dev == guard["device"]
                    and not any(root.iterdir()) and attempt["error"].startswith("PermissionError(13,")
                    and "process" not in attempt and Path(attempt["path"]).parent == root):
                attempt["scope_observation"] = "legacy_launch_denied_before_worker_spawn"
                status.update(state="PENDING", reason="legacy_launch_fenced", resume_from=None)

    @staticmethod
    def runner_cleanup_verified(status):
        cleanup = status.get("cleanup", {})
        observed = cleanup.get("last_observation", {})
        return (status.get("worker_may_be_live") is False and cleanup.get("verified") is True
                and observed.get("verified_empty") is True
                and all(not observed.get(key) for key in ("owned_live", "unconfirmed_live", "unsupported_live")))

    def recover_attempt(self, name, status):
        attempt = status["attempts"][-1]
        path = Path(attempt["path"])
        gpu = attempt["gpu"]
        if (gpu not in DEVICES or path.parent.resolve() != (self.output / "jobs" / name).resolve()
                or marked_members(attempt["token"])):
            raise ValueError(f"Unverified attempt identity or live worker for {name}")
        if read(path / "result.json", {}).get("status") == "COMPLETE":
            return {"state": "BLOCKED", "reason": "artifact_exit_code_unavailable_after_coordinator_loss"}
        safe, resume_from, progress = self.retry_point(self.jobs[name], attempt)
        if safe:
            reason = ("coordinator_loss_resume_saved_checkpoint" if resume_from is not None
                      else "coordinator_loss_before_saved_training_progress")
            return {"state": "RETRY", "reason": reason, "resume_from": resume_from,
                    "failed_attempt_has_updates": progress, "exit_code": None}
        return {"state": "BLOCKED", "reason": "coordinator_loss_no_verified_checkpoint_for_updates"}

    def retry_point(self, job, attempt):
        path = Path(attempt["path"])
        previous = attempt.get("resume_from")
        ran_updates = any(log.stat().st_size for log in [*path.glob("updates.jsonl"),
                                                       *path.glob("stages/train-*/updates.jsonl")])
        if job["family"] == "grid":
            for candidate in (path, Path(previous) if previous else None):
                checkpoint = candidate / "last.pt" if candidate is not None else None
                if checkpoint is not None and checkpoint.is_file() and checkpoint.stat().st_size > 0:
                    return True, str(candidate), ran_updates
        else:
            for candidate in (path, Path(previous) if previous else None):
                if candidate is None:
                    continue
                pipeline = self.attempt_receipt(job["id"], candidate / "pipeline.json")
                stage = candidate / "stages" / "train-000064"
                exited = self.attempt_receipt(job["id"], stage / "stage_exit.json")
                saved = (exited.get("exit_code") == 0 and exited.get("timed_out") is False
                         and (stage / "receipt.json").is_file())
                if pipeline and (pipeline.get("stages") or saved or not ran_updates):
                    return True, str(candidate), ran_updates
        return not ran_updates and previous is None, None, ran_updates

    def event(self, event, **parts):
        append(self.output / "events.jsonl", {"event": event, **parts})

    def persist(self):
        self.state["updated_at"] = utc()
        atomic(self.output / "queue.json", self.state)

    def on_gpu(self, gpu, family=None):
        return [child for child in self.children.values()
                if child.device == gpu and (family is None or child.job["family"] == family)]

    def refresh(self, snapshot, now):
        tokens = {child.token: child.job["id"] for child in self.children.values()}
        for gpu, observation in snapshot.items():
            device = self.devices[gpu]
            was_external = device.external
            device.observed = observation
            device.external = [app for app in observation["apps"] if app["marker"] not in tokens]
            self.track_external_groups(gpu, device)
            device.owned = {}
            for app in observation["apps"]:
                name = tokens.get(app["marker"])
                if name is not None:
                    device.owned[name] = device.owned.get(name, 0) + app["used"]
            if device.external or device.external_groups:
                device.quiet_since = None
            elif device.quiet_since is None:
                device.quiet_since = now
            if [app["pid"] for app in was_external] != [app["pid"] for app in device.external]:
                self.event("external_process_change", gpu=gpu, pids=[app["pid"] for app in device.external])

    def track_external_groups(self, gpu, device):
        # Read only the known GPU producer's process-group leader/parent identity.
        # A live dedicated launcher can be between CUDA children.
        def identity(pid):
            try:
                record = proc_identity(pid)
                return record if record["state"] != "Z" else None
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                return None

        for pid, old in list(device.external_groups.items()):
            record = identity(pid)
            if record is None or record["start_ticks"] != old["start_ticks"]:
                del device.external_groups[pid]
                self.event("external_launcher_gone", gpu=gpu, pid=pid, start_ticks=old["start_ticks"])
        for app in device.external:
            leader = app.get("pgid")
            if leader is None or leader in (app["pid"], app.get("session")):
                leader = app.get("ppid")
            if leader in (None, 1, app.get("session")) or leader in device.external_groups:
                continue
            record = identity(leader)
            if record and record["uid"] == app["uid"] and record["pgid"] == app["pgid"]:
                device.external_groups[leader] = record
                self.event("external_launcher_observed", gpu=gpu, identity=record)

    def launch(self, job, gpu, now):
        name = job["id"]
        if not allows(self.scope, job):
            self.event("scope_refused_launch", id=name, gpu=gpu)
            return
        status = self.state["jobs"][name]
        previous = status["attempts"]
        commit, release = status["source_commit"], Path(status["source_release"])
        source = release / "experiments" / "ipa_eight"
        spec = {
            **job, "commit": commit, "source_commit": commit, "gpu_uuid": gpu,
            "validation_axis": str((source / job["validation_axis"]).resolve()),
            "resume_from": status.pop("resume_from", previous[-1]["path"] if previous else None),
            "supervisor_phase_gate": job["family"] == "llama",
            "attempt": len(previous) + 1,
        }
        path = self.output / "jobs" / name / f"attempt-{len(previous) + 1:03}"
        token = uuid.uuid4().hex
        env = worker_env(job["family"], gpu)
        env.update({MARKER: token}, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2",
                   TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="2",
                   PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
        argv = self.worker_argv(job, path)
        attempt = {"path": str(path), "gpu": gpu, "token": token, "started_at": utc(), "argv": argv,
                   "source_commit": commit, "cwd": str(release), "resume_from": spec["resume_from"]}
        previous.append(attempt)
        status.update(state="CLAIMED", attempt=len(previous), gpu=gpu)
        self.persist()

        try:
            path.mkdir(parents=True, exist_ok=False)
            atomic(path / "job.json", spec)
            with (path / "worker.log").open("xb") as log:
                process = subprocess.Popen(argv, cwd=release, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, pass_fds=(self.devices[gpu].lease.fileno(),))
        except OSError as error:
            attempt.update(ended_at=utc(), error=repr(error))
            status.update(state="FAILED", reason="spawn_failed")
            self.persist()
            self.event("spawn_failed", id=name, attempt=len(previous), error=repr(error))
            return
        identity = proc_identity(process.pid)
        child = Child(job, gpu, path, process, identity, token, now)
        self.children[name] = child
        attempt["process"] = identity
        status.update(state="ACTIVE", reason="worker_started")
        self.event("dispatch", id=name, attempt=len(previous), gpu=gpu, pid=process.pid, argv=argv)
        self.persist()

    def worker_argv(self, job, path):
        entry = "formal_grid" if job["family"] == "grid" else "formal_llama"
        return [self.inventory[job["unit"]]["assets"]["python"], "-B", "-m",
                f"experiments.ipa_eight.{entry}",
                "--job-spec", str(path / "job.json"), "--out", str(path)]

    def launch_preflight(self, gpu, now):
        path = self.output / "preflight"
        path.mkdir(exist_ok=False)
        token = uuid.uuid4().hex
        env = worker_env("grid", gpu)
        env.update({MARKER: token}, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                   MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
        python = self.inventory["grid-beauty-ed-42"]["assets"]["python"]
        argv = [python, "-B", "-m", "experiments.ipa_eight.formal_grid_check",
                "--commit", self.commit, "--gpu-out", str(path / "readout")]
        with (path / "worker.log").open("xb") as log:
            process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, pass_fds=(self.devices[gpu].lease.fileno(),))
        self.children[GRID_PREFLIGHT] = Child({"id": GRID_PREFLIGHT, "family": "preflight"}, gpu,
                                              path, process, proc_identity(process.pid), token, now)
        self.state["grid_preflight"].update(status="ACTIVE", gpu=gpu, pid=process.pid,
                                            argv=argv, started_at=utc())
        self.event("grid_gpu_regression_launched", gpu=gpu, pid=process.pid, argv=argv)
        self.persist()

    def pause(self, child, reason):
        if child.pause_reason is None:
            child.pause_reason = reason
            atomic(child.out / "pause.request", {"reason": reason, "at": utc()})
            self.event("grid_cooperative_pause", id=child.job["id"], reason=reason, gpu=child.device)

    def pause_one(self, grid, reason):
        if grid and not any(child.pause_reason for child in grid):
            self.pause(grid[-1], reason)

    @staticmethod
    def grid_paused(name, path, end):
        checkpoint = path / "last.pt"
        return (end.get("id") == name and end.get("status") == "PAUSED"
                and type(end.get("step")) is int and 1 <= end["step"] <= 600
                and Path(end.get("checkpoint", "")) == checkpoint and checkpoint.is_file()
                and checkpoint.stat().st_size > 0)

    @staticmethod
    def verified_result(job, end):
        if end.get("id") != job["id"] or end.get("status") != "COMPLETE":
            return False
        if job["family"] == "grid":
            return True  # The frozen GRID worker verifies native outputs before writing this receipt.
        try:
            selected = end["selected"]
            validations = selected["validations"]
            tests = end["test"]
            return (end.get("updates") == job["optimizer_updates"]
                    and end.get("method", "PU") == job["method"]
                    and end.get("training_windows") == job["optimizer_updates"] * job["batch"]
                    and [row["checkpoint"]["step"] for row in validations] == list(range(64, 385, 64))
                    and selected.get("last") == validations[-1]["checkpoint"]
                    and selected.get("best") == max(
                        ({**row["checkpoint"], "score": row["score"]} for row in validations),
                        key=lambda candidate: candidate["score"])
                    and all(Path(row["checkpoint"]["file"]).stat().st_size == row["checkpoint"]["bytes"]
                            and 0 <= row["score"] <= 1 for row in validations)
                    and set(tests) == set(CONDITIONS)
                    and all(tests[condition]["metrics"][condition]["users"] == job["test_users"]
                            and tests[condition]["metrics"][condition]["candidates"] == job["test_users"] * 20
                            and Path(tests[condition]["predictions"]).stat().st_size > 0
                            for condition in CONDITIONS))
        except (KeyError, TypeError, IndexError, OSError, ValueError, AttributeError):
            return False

    def record_first_start(self, status, phase, *, emit):
        if (phase.get("phase") != "train" or phase.get("step") != 64
                or type(phase.get("pid")) is not int or type(phase.get("started_unix")) not in {int, float}):
            raise ValueError("Invalid first formal LLaMA stage launch receipt")
        status["first_stage_started_unix"] = phase["started_unix"]
        if emit:
            self.event("llama_first_train_worker", id=phase["job_id"], pid=phase["pid"],
                       started_unix=phase["started_unix"])

    def note_first_start(self, child, status):
        if child.job["family"] != "llama" or "first_stage_started_unix" in status:
            return
        receipt = self.attempt_receipt(child.job["id"], child.out / "stages/train-000064/launch.json")
        if receipt:
            if receipt.get("job_id") != child.job["id"] or receipt.get("gpu") != child.device:
                self.event("invalid_llama_launch_receipt", id=child.job["id"], receipt=receipt)
            else:
                try:
                    self.record_first_start(status, receipt, emit=True)
                except ValueError as error:
                    self.event("invalid_llama_launch_receipt", id=child.job["id"], error=str(error))

    def reap(self, now):
        for name, child in list(self.children.items()):
            if name in self.state["jobs"]:
                self.note_first_start(child, self.state["jobs"][name])
            code = child.process.poll()
            budget = {"grid": GRID_LIMIT_SECONDS, "preflight": 1800}.get(child.job["family"])
            timed = budget is not None and now - child.started >= budget
            if code is None and not timed:
                continue
            # Allow normally exiting pool helpers a bounded grace. Verify task ownership
            # again via pidfd before terminating this attempt's leaked descendants.
            members = marked_members(child.token)
            if members and code is not None:
                until = time.monotonic() + 3
                while members and time.monotonic() < until:
                    time.sleep(0.15)
                    members = marked_members(child.token)
            needed_cleanup = bool(members)
            for sig in (signal.SIGTERM, signal.SIGKILL):
                if not members:
                    break
                signal_members(child.token, members, sig)
                until = time.monotonic() + 3
                while members and time.monotonic() < until:
                    time.sleep(0.15)
                    members = marked_members(child.token)
            if members:
                self.event("worker_cleanup_unverified", id=name, members=members)
                raise RuntimeError(f"Attempt {name} still has live descendants")
            code = child.process.poll()
            if name == GRID_PREFLIGHT:
                check = read(child.out / "readout" / "check.json", {})
                actual = (check.get("cuda_rng_verified") is True and len(check.get("updates", [])) == 2
                          and check.get("validation", {}).get("users") == 512
                          and set(check.get("bounded_test", {})) == {"Normal", "S2", "S3a", "S3b", "S4"}
                          and bool(check.get("parameter_changes")))
                result = "PASSED" if code == 0 and not needed_cleanup and actual else "FAILED"
                self.state["grid_preflight"].update(status=result, ended_at=utc(), exit_code=code,
                                                    cleanup_needed=needed_cleanup)
                self.event("grid_gpu_regression_exit", **self.state["grid_preflight"])
                del self.children[name]
                self.persist()
                continue
            end = self.attempt_receipt(name, child.out / "result.json")
            failure = self.attempt_receipt(name, child.out / "failure.json")
            status = self.state["jobs"][name]
            attempt = status["attempts"][-1]
            attempt.update(ended_at=utc(), elapsed_seconds=now - child.started, exit_code=code,
                           result=end.get("status"), cleanup_needed=needed_cleanup)
            intact_source = (child.job["family"] == "grid" or
                             end.get("source_commit") == attempt["source_commit"])
            if code == 0 and intact_source and self.verified_result(child.job, end) and not needed_cleanup:
                state, reason = "COMPLETE", "worker_verified_artifacts"
            elif (code == 0 and child.job["family"] == "grid"
                  and self.grid_paused(name, child.out, end)
                  and child.pause_reason and not needed_cleanup):
                state, reason = "RETRY", child.pause_reason
            else:
                with (child.out / "worker.log").open("rb") as stream:
                    stream.seek(0, os.SEEK_END)
                    stream.seek(max(0, stream.tell() - 32 * 1024))
                    log_end = stream.read().decode(errors="replace")
                oom = ("torch.OutOfMemoryError:" in log_end or
                       "torch.cuda.OutOfMemoryError:" in log_end or
                       failure.get("kind") in {"CUDA_OOM", "CUDA_OUT_OF_MEMORY"} or
                       any(self.attempt_receipt(name, path).get("kind") == "CUDA_OUT_OF_MEMORY"
                           for path in child.out.glob("stages/*/failure.json")))
                retryable = oom or failure.get("retryable") is True
                count = status.get("ordinary_retries", 0)
                safe_restart, resume_from, has_progress = self.retry_point(child.job, attempt)
                if retryable and count < 1 and safe_restart:
                    state, reason = "RETRY", "classified_transient_failure"
                    status["ordinary_retries"] = count + 1
                    status["resume_from"] = resume_from
                    attempt["retry_boundary"] = {"resume_from": resume_from,
                                                 "failed_attempt_has_updates": has_progress}
                    device = self.devices[child.device]
                    device.cooldown = now + 90
                    if oom and child.job["family"] == "grid":
                        device.grid_mib += 512
                    elif oom:
                        device.llama_extra_mib += 512
                else:
                    state = "FAILED"
                    if timed:
                        reason = "timeout"
                    elif retryable and not safe_restart:
                        reason = "no_verified_checkpoint_for_retry"
                    else:
                        reason = "worker_or_artifact_failure"
            status.update(state=state, reason=reason)
            if state == "RETRY" and reason == "classified_transient_failure":
                status["retry_after_unix"] = time.time() + 90
                if child.job["family"] == "llama":
                    status["retry_gpu"] = child.device
            del self.children[name]
            self.event("worker_exit", id=name, state=state, reason=reason, **attempt)
            self.persist()

    def attempt_receipt(self, name, path):
        try:
            receipt = read(path, {})
            if not isinstance(receipt, dict):
                raise ValueError("Attempt receipt must be a JSON object")
            return receipt
        except (ValueError, OSError) as error:
            self.event("invalid_attempt_receipt", id=name, path=str(path), error=repr(error))
            return {}

    def take_lease(self, gpu):
        device = self.devices[gpu]
        if device.lease is None:
            device.lease = self.lease(gpu)
            if device.lease is not None:
                self.event("canonical_gpu_lease_acquired", gpu=gpu)
        return device.lease is not None

    def set_reason(self, gpu, reason):
        device = self.devices[gpu]
        if reason != device.previous_reason:
            device.previous_reason = reason
            self.event("admission_state", gpu=gpu, reason=reason)

    def select_grid(self, now):
        for framework in FRAMEWORKS:
            jobs = [job for job in self.jobs.values() if job["framework"] == framework]
            pending = [job for job in jobs if self.state["jobs"][job["id"]]["state"] in {"PENDING", "RETRY"}
                       and self.retry_ready(self.state["jobs"][job["id"]], now)]
            if any(self.state["jobs"][job["id"]]["state"] != "COMPLETE" for job in jobs):
                return pending[0] if pending else None
        return None

    @staticmethod
    def retry_ready(status, now):
        return (status.get("retry_not_before", 0) <= now
                and status.get("retry_after_unix", 0) <= time.time())

    def select_llama(self, gpu, now):
        statuses = self.state["jobs"]
        llama_jobs = [job for job in self.jobs.values()
                      if job["family"] == "llama" and allows(self.scope, job)]
        for job in llama_jobs:
            status = statuses[job["id"]]
            if (status["state"] == "RETRY" and status.get("retry_gpu") == gpu
                    and "first_stage_started_unix" in status):
                return job if self.retry_ready(status, now) else None
        for job in llama_jobs:
            status = statuses[job["id"]]
            if ("first_stage_started_unix" in status
                    or status["state"] in {"COMPLETE", "FAILED", "BLOCKED"}):
                continue
            if (status["state"] in {"PENDING", "RETRY"}
                    and status.get("retry_gpu", gpu) == gpu and self.retry_ready(status, now)):
                return job
            # The previous method was claimed but has yet to start a real
            # train process. Gate the next first launch on its launch receipt.
            break
        return None

    def await_llama_retry(self, gpu):
        return any(self.jobs[name]["family"] == "llama" and status["state"] == "RETRY"
                   and allows(self.scope, self.jobs[name])
                   and status.get("retry_gpu") == gpu for name, status in self.state["jobs"].items())

    def quiet(self, device, now):
        return device.quiet_since is not None and now - device.quiet_since >= QUIET_SECONDS

    def llama_phase_headroom(self, gpu):
        other_load = any(child.phase_request and not self.devices[child.device].owned.get(child.job["id"])
                         for child in self.children.values()
                         if child.job["family"] == "llama" and child.device != gpu)
        needed = LLAMA_LOAD_HOST_GIB + (LLAMA_LOAD_HOST_GIB - 16 if other_load else 0)
        return self.host_available_bytes >= needed * GIB

    def admit(self, gpu, now, under_lease=False):
        device = self.devices[gpu]
        grid = self.on_gpu(gpu, "grid")
        probes = self.on_gpu(gpu, "preflight")
        llama = self.on_gpu(gpu, "llama")
        if len(grid) > 2 or len(llama) > 1:
            raise RuntimeError(f"Duplicate claimed experiment slots for {gpu}")
        free = device.observed["free"]
        external = [*device.external, *device.external_groups.values()]
        external_ok = (gpu == GPU0 and self.shared_uid is not None and
                       all(app["uid"] == self.shared_uid for app in external))
        if external and not external_ok:
            for child in grid:
                self.pause(child, "unapproved_external_gpu_couse")
            self.set_reason(gpu, "external_gpu_process")
            return
        if not self.resources_safe:
            for child in grid:
                self.pause(child, "host_storage_or_ram_pressure")
            self.set_reason(gpu, "host_storage_or_ram_pressure")
            return
        if now < device.cooldown:
            self.set_reason(gpu, "resource_retry_cooldown")
            return
        floor = SHARED_FREE_MIB if external else FREE_MIB
        grid_gap = sum(max(0, device.grid_mib - device.owned.get(child.job["id"], 0))
                       for child in [*grid, *probes])
        usable = free - floor - grid_gap
        if external and usable < 0 and grid:
            self.pause(grid[-1], "shared_gpu_memory_pressure")
            self.set_reason(gpu, "shared_gpu_memory_pressure")
            return

        # Keep a slot available through the train/validation/evaluation pipeline,
        # including GPU-free preparation and the gaps between child processes.
        next_llama = self.select_llama(gpu, now) if not llama else None
        if next_llama and not external:
            if not self.quiet(device, now):
                self.set_reason(gpu, "waiting_for_external_gpu_quiet_interval")
                return
            if not self.llama_phase_headroom(gpu):
                self.set_reason(gpu, "host_memory_wait_for_llama_load")
                return
            if usable < MIN_FREE_MIB["train"] + device.llama_extra_mib:
                self.pause_one(grid, "reserve_gpu_for_llama_start")
                self.set_reason(gpu, "reserving_memory_for_llama_start")
                return
            if not under_lease:
                self.admit_under_fresh_lease(gpu, now)
                return
            self.launch(next_llama, gpu, now)
            self.set_reason(gpu, "llama_launched_for_phase_admission")
            return
        if not llama and not external and self.await_llama_retry(gpu):
            self.set_reason(gpu, "llama_attempt_waiting_to_resume")
            return

        if llama:
            child = llama[0]
            name = child.job["id"]
            request = read(child.out / "phase_request.json")
            ack = read(child.out / "phase_admit.json", {})
            if not request:
                self.set_reason(gpu, "llama_preparation_or_phase_transition")
                return
            phase = request.get("phase")
            if (request.get("job_id") != name or phase not in MIN_FREE_MIB
                    or request.get("min_free_mib") != MIN_FREE_MIB[phase]
                    or not re.fullmatch(r"[0-9a-f]{32}", request.get("token", ""))):
                raise ValueError(f"Invalid LLaMA phase memory request for {name}")
            required = request["min_free_mib"] + device.llama_extra_mib
            if ack.get("token") != request["token"]:
                if not allows(self.scope, child.job):
                    self.set_reason(gpu, "deferred_llama_phase_not_admitted")
                    return
                if external or not self.quiet(device, now):
                    self.set_reason(gpu, "llama_phase_waiting_for_external_gpu_quiet")
                    return
                if not self.llama_phase_headroom(gpu):
                    self.set_reason(gpu, "host_memory_wait_for_llama_phase")
                    return
                if usable < required:
                    self.pause_one(grid, "reserve_gpu_for_llama_phase")
                    self.set_reason(gpu, "reserving_memory_for_llama_phase")
                    return
                if not under_lease:
                    self.admit_under_fresh_lease(gpu, now)
                    return
                atomic(child.out / "phase_admit.json", {"token": request["token"], "at": utc(),
                                                       "gpu_uuid": gpu, "free_mib": free})
                self.event("llama_phase_admit", id=name, gpu=gpu, request=request, free_mib=free)
                child.phase_request = request
                child.phase_samples.clear()
                self.set_reason(gpu, f"llama_phase_admitted_{phase}")
                return
            llama_used = device.owned.get(name, 0)
            if phase in {"validation", "evaluation"}:
                observed = self.bf16_reservation(child, request, llama_used, now)
                if observed is not None:
                    required = observed
                    if not external:
                        usable += FREE_MIB - LIVE_BF16_FREE_MIB
            usable -= max(0, required - llama_used)
            if usable < 0 and grid:
                self.pause_one(grid, "llama_live_memory_pressure")
                self.set_reason(gpu, "llama_live_memory_pressure")
                return
        if len(grid) >= 2:
            self.set_reason(gpu, "two_grid_slots_active")
            return
        if self.state["grid_preflight"]["status"] not in {"PASSED", "FIXTURE_SUPPLIED"}:
            if self.state["grid_preflight"]["status"] == "PENDING" and usable >= device.grid_mib:
                if not under_lease:
                    self.admit_under_fresh_lease(gpu, now)
                    return
                self.launch_preflight(gpu, now)
            self.set_reason(gpu, "grid_gpu_regression_required")
            return
        job = self.select_grid(now)
        if not job:
            self.set_reason(gpu, "no_dispatchable_grid_in_active_framework")
            return
        if usable < device.grid_mib:
            self.set_reason(gpu, "insufficient_memory_for_grid_slot")
            return
        if not under_lease:
            self.admit_under_fresh_lease(gpu, now)
            return
        self.launch(job, gpu, now)
        self.set_reason(gpu, "grid_slot_dispatched")

    def admit_under_fresh_lease(self, gpu, now):
        if not self.take_lease(gpu):
            self.set_reason(gpu, "canonical_exclusive_lease_busy")
            return
        try:
            self.refresh(self.observe_devices(), now)
        except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as error:
            for device in self.devices.values():
                device.quiet_since = None
            self.event("gpu_readback_failed_under_lease", gpu=gpu, error=repr(error))
            return
        self.admit(gpu, now, under_lease=True)

    def bf16_reservation(self, child, request, used, now):
        if not child.phase_samples or child.phase_samples[-1][0] != now:
            child.phase_samples.append((now, used))
        last = [mib for _, mib in child.phase_samples[-6:]]
        if len(last) != 6 or min(last) < 21000 or max(last) - min(last) > 128:
            return None
        stage = read(child.out / "status.json", {})
        if stage.get("token") != request["token"] or stage.get("status") != "RUNNING_PHASE":
            return None
        condition = request.get("condition") or "Normal"
        predictions = Path(stage["stage_dir"]) / "native" / condition / "predictions.jsonl"
        if not predictions.is_file() or predictions.stat().st_size == 0:
            return None
        # E's long BF16 evaluation used 22,306 MiB per process. Keep
        # that prior and separate margins for measured peaks and free memory.
        peak = max(22306, max(mib for _, mib in child.phase_samples))
        return peak + 96 + self.devices[child.device].llama_extra_mib

    @staticmethod
    def observe_devices():
        return gpu_snapshot()

    @staticmethod
    def lease(gpu):
        return lease_gpu(gpu)

    def sample(self, now):
        host = host_counters(self.output)
        fs = os.statvfs(self.output)
        host["output_disk_free_inodes"] = fs.f_favail
        self.host_available_bytes = int(next(line.split()[1]
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:"))) * 1024
        host["memory_available_bytes"] = self.host_available_bytes
        self.resources_safe = (host["output_disk_free_bytes"] >= DISK_STOP_GIB * GIB and
                               host["output_disk_free_inodes"] >= 100000 and
                               host["memory_available_bytes"] >= 16 * GIB)
        try:
            observation = self.observe_devices()
        except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as error:
            for device in self.devices.values():
                device.quiet_since = None
            self.event("gpu_query_failed_no_admission", error=repr(error))
            return False
        self.refresh(observation, now)
        self.state["resources"] = {
            "at": utc(), "unix_seconds": time.time(), "host": host,
            "gpus": observation, "host_safe": self.resources_safe,
            "gpu0_known_external_group_leaders": list(self.devices[GPU0].external_groups.values()),
            "known_external_group_leaders": {gpu: list(device.external_groups.values())
                                             for gpu, device in self.devices.items()},
            "workers": {name: {"process": proc_usage(child), "gpu": child.device,
                               "progress": read(child.out / ("progress.json" if child.job["family"] == "grid"
                                                             else "status.json"), {}),
                               "pause_requested": child.pause_reason}
                        for name, child in self.children.items()},
        }
        append(self.output / "resources.jsonl", self.state["resources"])
        return True

    def tick(self, now):
        permit = read(self.output / "gpu0-grid-share.json")
        if permit and self.shared_uid is None:
            if (permit.get("schema") != 1 or permit.get("job_id") not in
                    {self.state["job_id"], self.state.get("previous_job_id")}
                    or permit.get("gpu") != GPU0 or permit.get("scope") != "grid_only"
                    or permit.get("authorizing_operator_uid") != os.getuid()
                    or type(permit.get("external_uid")) is not int):
                raise ValueError("Invalid GPU0 shared-use permission receipt")
            self.shared_uid = permit["external_uid"]
            self.state["grid_share_gpu0_uid"] = self.shared_uid
            self.event("scoped_gpu0_grid_sharing_authorized", permit=permit)
        self.reap(now)
        self.block_grid_after_failure()
        if self.sample(now):
            for gpu in DEVICES:
                self.admit(gpu, now)
        for gpu, device in self.devices.items():
            if device.lease is not None and not self.on_gpu(gpu):
                device.lease.close()
                device.lease = None
        self.state["gpu_admission"] = {gpu: device.previous_reason for gpu, device in self.devices.items()}
        self.persist()

    def block_grid_after_failure(self):
        statuses = self.state["jobs"]
        barrier = "grid_preflight_failed" if self.state["grid_preflight"]["status"] == "FAILED" else None
        for framework in FRAMEWORKS:
            current = [statuses[job["id"]] for job in self.jobs.values() if job["framework"] == framework]
            if barrier:
                for status in current:
                    if status["state"] in {"PENDING", "RETRY"}:
                        status.update(state="BLOCKED", reason=barrier)
            if all(status["state"] in {"COMPLETE", "FAILED", "BLOCKED"} for status in current):
                if any(status["state"] != "COMPLETE" for status in current):
                    barrier = barrier or f"required_grid_framework_{framework}_incomplete"
            else:
                break

    def terminal(self):
        if self.children:
            return None
        states = {status["state"] for name, status in self.state["jobs"].items()
                  if allows(self.scope, self.jobs[name])}
        if states == {"COMPLETE"}:
            return ("COMPLETE_WITH_DEFERRED" if any(not allows(self.scope, job) for job in self.jobs.values())
                    else "COMPLETE")
        if states <= {"COMPLETE", "FAILED", "BLOCKED"}:
            return "BLOCKED"
        return None

    def run(self):
        self.event("queue_started", commit=self.commit, jobs=len(self.jobs), shared_uid=self.shared_uid)
        if self.scope:
            self.event("execution_scope_adopted", scope=self.scope,
                       allowed=[name for name, job in self.jobs.items() if allows(self.scope, job)],
                       deferred=[name for name, job in self.jobs.items() if not allows(self.scope, job)])
        while self.stop_signal is None:
            now = time.monotonic()
            self.tick(now)
            outcome = self.terminal()
            if outcome:
                break
            time.sleep(max(0, self.interval - (time.monotonic() - now)))
        else:
            outcome = "INTERRUPTED"
        self.state.update(outcome=outcome, ended_at=utc())
        self.persist()
        self.event("queue_stopped", outcome=outcome)
        return 0 if outcome in {"COMPLETE", "COMPLETE_WITH_DEFERRED"} else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--share-gpu0-uid", type=int)
    parser.add_argument("--migrate-from")
    parser.add_argument("--migration-receipt", type=Path)
    parser.add_argument("--recover-from")
    parser.add_argument("--scope-handoff-receipt", type=Path)
    args = parser.parse_args()
    job = os.environ["GRID_JOB_ID"]
    if not re.fullmatch(r"ipa-formal-[a-z0-9-]+", job) or not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        parser.error("invalid release or runner job id")
    if bool(args.migrate_from) != bool(args.migration_receipt):
        parser.error("migration requires both original commit and a verified drain receipt")
    if args.recover_from and (args.migrate_from or args.recover_from == job
                              or not re.fullmatch(r"ipa-formal-[a-z0-9-]+", args.recover_from)):
        parser.error("recovery requires a distinct predecessor runner job from the same expanded queue")
    if args.scope_handoff_receipt and not args.recover_from:
        parser.error("a scope handoff receipt requires a verified predecessor runner")
    plan = read(HERE / "formal_matrix.json")
    if plan != build():
        raise RuntimeError("Frozen matrix does not match audited historical receipts")
    root = DATA / "formal-runs"
    root.mkdir(mode=0o700, exist_ok=True)
    if os.statvfs(root).f_bavail * os.statvfs(root).f_frsize < DISK_START_GIB * GIB:
        raise RuntimeError("Insufficient capacity for formal predictions and checkpoint retention")
    # The directory claim and the runner request prevent duplicate launches,
    # including launches from another job ID for the same fixed campaign.
    output = root / "ipa-72-grid-1-pu-20261210"
    job_directory = Path(os.environ["GRID_JOB_DIR"])
    recover = job_directory.parent / args.recover_from if args.recover_from else None
    if args.migrate_from:
        inherit = read(args.migration_receipt)
        if inherit is None or args.migrate_from != inherit.get("original_commit"):
            raise ValueError("Verified drain receipt does not match the requested original release")
    else:
        inherit = None
        if recover is None:
            output.mkdir(mode=0o700, exist_ok=False)
    with (output / ".campaign.lock").open("a+b") as claim:
        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (job_directory / "output" / "ipa-formal").symlink_to(output, target_is_directory=True)
        queue = Queue(plan, output, args.commit, POLL_SECONDS, args.share_gpu0_uid,
                      require_gpu_regression=True, inherit=inherit, recover=recover,
                      scope_handoff=read(args.scope_handoff_receipt) if args.scope_handoff_receipt else None)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda signum, frame: setattr(queue, "stop_signal", signum))
        raise SystemExit(queue.run())


if __name__ == "__main__":
    main()
