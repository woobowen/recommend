"""Run the fixed IPA formal queue inside the existing detached workgroup."""
import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import uuid

from .benchmark_coordinator import host_counters, proc_identity, proc_usage
from .config import units
from .formal_matrix import FRAMEWORKS, HERE, build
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
PU_START_MIB = 20500
GIB = 1024 ** 3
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
    pu_extra_mib: int = 0
    previous_reason: str | None = None


class Queue:
    """Single writer for the matrix, attempts and physical GPU leases."""

    def __init__(self, plan, output, commit, interval, shared_uid, *, require_gpu_regression=False):
        self.plan = plan
        self.jobs = {job["id"]: job for job in plan["jobs"]}
        self.output, self.commit, self.interval = output, commit, interval
        self.shared_uid = shared_uid
        self.inventory = units()
        self.children = {}
        self.devices = {gpu: Device() for gpu in DEVICES}
        self.resources_safe = True
        self.started = utc()
        self.stop_signal = None
        self.state = {
            "schema": 1, "commit": commit, "job_id": os.environ.get("GRID_JOB_ID"),
            "started_at": self.started, "coordinator": proc_identity(os.getpid()),
            "grid_share_gpu0_uid": shared_uid, "jobs": {
                name: {"state": "PENDING", "attempts": []} for name in self.jobs
            }, "grid_preflight": {"status": "PENDING" if require_gpu_regression else "FIXTURE_SUPPLIED"},
        }
        if (output / "queue.json").exists():
            raise RuntimeError("Existing queue; inspect previous attempts before any recovery")
        atomic(output / "queue.json", self.state)
        atomic(output / "matrix.json", plan)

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
            if gpu == GPU0:
                self.track_external_groups(device)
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

    def track_external_groups(self, device):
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
                self.event("external_gpu0_launcher_gone", pid=pid, start_ticks=old["start_ticks"])
        for app in device.external:
            leader = app.get("pgid")
            if leader is None or leader in (app["pid"], app.get("session")):
                leader = app.get("ppid")
            if leader in (None, 1, app.get("session")) or leader in device.external_groups:
                continue
            record = identity(leader)
            if record and record["uid"] == app["uid"] and record["pgid"] == app["pgid"]:
                device.external_groups[leader] = record
                self.event("external_gpu0_launcher_observed", identity=record)

    def launch(self, job, gpu, now):
        name = job["id"]
        status = self.state["jobs"][name]
        previous = status["attempts"]
        spec = {
            **job, "commit": self.commit, "source_commit": self.commit, "gpu_uuid": gpu,
            "validation_axis": str((HERE / job["validation_axis"]).resolve()),
            "resume_from": previous[-1]["path"] if previous else None,
            "supervisor_phase_gate": job["family"] == "llama",
            "attempt": len(previous) + 1,
        }
        path = self.output / "jobs" / name / f"attempt-{len(previous) + 1:03}"
        path.mkdir(parents=True, exist_ok=False)
        token = uuid.uuid4().hex
        atomic(path / "job.json", spec)
        env = worker_env(job["family"], gpu)
        env.update({MARKER: token}, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2",
                   TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="2",
                   PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
        argv = self.worker_argv(job, path)
        attempt = {"path": str(path), "gpu": gpu, "token": token, "started_at": utc(), "argv": argv}
        previous.append(attempt)
        status.update(state="CLAIMED", attempt=len(previous), gpu=gpu)
        self.persist()

        try:
            with (path / "worker.log").open("xb") as log:
                process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log,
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

    def reap(self, now):
        for name, child in list(self.children.items()):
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
            end = read(child.out / "result.json", {})
            failure = read(child.out / "failure.json", {})
            status = self.state["jobs"][name]
            attempt = status["attempts"][-1]
            attempt.update(ended_at=utc(), elapsed_seconds=now - child.started, exit_code=code,
                           result=end.get("status"), cleanup_needed=needed_cleanup)
            if code == 0 and end.get("id") == name and end.get("status") == "COMPLETE" and not needed_cleanup:
                state, reason = "COMPLETE", "worker_verified_artifacts"
            elif (code == 0 and end.get("id") == name and end.get("status") == "PAUSED"
                  and child.pause_reason and len(status["attempts"]) < 9 and not needed_cleanup):
                state, reason = "RETRY", child.pause_reason
            else:
                with (child.out / "worker.log").open("rb") as stream:
                    stream.seek(0, os.SEEK_END)
                    stream.seek(max(0, stream.tell() - 32 * 1024))
                    log_end = stream.read().decode(errors="replace")
                oom = ("torch.OutOfMemoryError:" in log_end or
                       "torch.cuda.OutOfMemoryError:" in log_end or
                       failure.get("kind") in {"CUDA_OOM", "CUDA_OUT_OF_MEMORY"} or
                       any(read(path, {}).get("kind") == "CUDA_OUT_OF_MEMORY"
                           for path in child.out.glob("stages/*/failure.json")))
                retryable = oom or failure.get("retryable") is True
                count = status.get("ordinary_retries", 0)
                has_progress = ((child.out / "updates.jsonl").exists() or
                                any(child.out.glob("stages/train-*/updates.jsonl")))
                safe_restart = (not has_progress or failure.get("resume_safe") is True or
                                (child.out / "last.pt").is_file() or (child.out / "pipeline.json").is_file())
                if retryable and count < 1 and safe_restart:
                    state, reason = "RETRY", "classified_transient_failure"
                    status["ordinary_retries"] = count + 1
                    device = self.devices[child.device]
                    device.cooldown = now + 90
                    if oom and child.job["family"] == "grid":
                        device.grid_mib += 512
                    elif oom:
                        device.pu_extra_mib += 512
                else:
                    state, reason = "FAILED", "timeout" if timed else "worker_or_artifact_failure"
            status.update(state=state, reason=reason)
            if state == "RETRY" and reason == "classified_transient_failure":
                status["retry_not_before"] = now + 90
            del self.children[name]
            self.event("worker_exit", id=name, state=state, reason=reason, **attempt)
            self.persist()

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
                       and self.state["jobs"][job["id"]].get("retry_not_before", 0) <= now]
            if any(self.state["jobs"][job["id"]]["state"] != "COMPLETE" for job in jobs):
                return pending[0] if pending else None
        return None

    def admit(self, gpu, now, under_lease=False):
        device = self.devices[gpu]
        grid = self.on_gpu(gpu, "grid")
        probes = self.on_gpu(gpu, "preflight")
        pu = self.jobs["llama-letter-instruments-a0-42-pu"]
        pu_status = self.state["jobs"][pu["id"]]["state"]
        llama = self.on_gpu(gpu, "llama")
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

        # No speculative new GRID claims during the short quiet interval or an
        # actual PU phase drain. Other GPU keeps taking work from the global queue.
        pu_clear = not external
        if gpu == GPU0 and pu_status in {"PENDING", "RETRY"} and pu_clear:
            if device.quiet_since is None or now - device.quiet_since < QUIET_SECONDS:
                self.set_reason(gpu, "waiting_for_external_gpu_quiet_interval")
                return
            if usable < PU_START_MIB + device.pu_extra_mib:
                if grid:
                    self.pause(grid[-1], "reserve_gpu0_for_pu_start")
                self.set_reason(gpu, "reserving_memory_for_pu_start")
                return
            if not under_lease:
                self.admit_under_fresh_lease(gpu, now)
                return
            self.launch(pu, gpu, now)
            self.set_reason(gpu, "pu_launched_for_phase_admission")
            return

        if llama:
            child = llama[0]
            request = read(child.out / "phase_request.json")
            ack = read(child.out / "phase_admit.json", {})
            if not request:
                self.set_reason(gpu, "pu_preparation_or_phase_transition")
                return
            required = request["min_free_mib"] + device.pu_extra_mib
            if not isinstance(required, int) or not 20000 <= required <= 24500:
                raise ValueError("Invalid PU phase memory request")
            if ack.get("token") != request["token"]:
                if not pu_clear or device.quiet_since is None or now - device.quiet_since < QUIET_SECONDS:
                    self.set_reason(gpu, "pu_phase_waiting_for_external_gpu_quiet")
                    return
                if usable < required:
                    if grid:
                        self.pause(grid[-1], "reserve_gpu0_for_pu_phase")
                    self.set_reason(gpu, "reserving_memory_for_pu_phase")
                    return
                if not under_lease:
                    self.admit_under_fresh_lease(gpu, now)
                    return
                atomic(child.out / "phase_admit.json", {"token": request["token"], "at": utc(),
                                                       "gpu_uuid": gpu, "free_mib": free})
                self.event("pu_phase_admit", id=pu["id"], gpu=gpu, request=request, free_mib=free)
                child.phase_request = request
                child.phase_samples.clear()
                self.set_reason(gpu, f"pu_phase_admitted_{request['phase']}")
                return
            llama_used = device.owned.get(pu["id"], 0)
            if request["phase"] in {"validation", "evaluation"}:
                observed = self.bf16_reservation(child, request, llama_used, now)
                if observed is not None:
                    required = observed
                    if not external:
                        usable += FREE_MIB - LIVE_BF16_FREE_MIB
            usable -= max(0, required - llama_used)
            if usable < 0 and grid:
                self.pause(grid[-1], "pu_live_memory_pressure")
                self.set_reason(gpu, "pu_live_memory_pressure")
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
        return peak + 96 + self.devices[child.device].pu_extra_mib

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
        host["memory_available_bytes"] = int(next(line.split()[1]
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:"))) * 1024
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
            if (permit.get("schema") != 1 or permit.get("job_id") != self.state["job_id"]
                    or permit.get("gpu") != GPU0 or permit.get("scope") != "grid_only"
                    or permit.get("authorizing_operator_uid") != os.getuid()
                    or type(permit.get("external_uid")) is not int):
                raise ValueError("Invalid GPU0 shared-use permission receipt")
            self.shared_uid = permit["external_uid"]
            self.state["grid_share_gpu0_uid"] = self.shared_uid
            self.event("scoped_gpu0_grid_sharing_authorized", permit=permit)
        self.reap(now)
        if self.sample(now):
            for gpu in DEVICES:
                self.admit(gpu, now)
        for gpu, device in self.devices.items():
            if device.lease is not None and not self.on_gpu(gpu):
                device.lease.close()
                device.lease = None
        self.state["gpu_admission"] = {gpu: device.previous_reason for gpu, device in self.devices.items()}
        self.persist()

    def terminal(self):
        statuses = self.state["jobs"]
        if self.children:
            return None
        grid = [statuses[name]["state"] for name, job in self.jobs.items() if job["family"] == "grid"]
        pu = statuses["llama-letter-instruments-a0-42-pu"]["state"]
        if all(state == "COMPLETE" for state in grid) and pu == "COMPLETE":
            return "COMPLETE"
        ready = any(status["state"] == "RETRY" for status in statuses.values())
        if (not ready and pu in {"COMPLETE", "FAILED"} and
                (self.select_grid(time.monotonic()) is None or self.state["grid_preflight"]["status"] == "FAILED")):
            return "BLOCKED"
        return None

    def run(self):
        self.event("queue_started", commit=self.commit, jobs=len(self.jobs), shared_uid=self.shared_uid)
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
        return 0 if outcome == "COMPLETE" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--share-gpu0-uid", type=int)
    args = parser.parse_args()
    job = os.environ["GRID_JOB_ID"]
    if not re.fullmatch(r"ipa-formal-[a-z0-9-]+", job) or not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        parser.error("invalid release or runner job id")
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
    output.mkdir(mode=0o700, exist_ok=False)
    (Path(os.environ["GRID_JOB_DIR"]) / "output" / "ipa-formal").symlink_to(output, target_is_directory=True)
    queue = Queue(plan, output, args.commit, POLL_SECONDS, args.share_gpu0_uid, require_gpu_regression=True)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: setattr(queue, "stop_signal", signum))
    raise SystemExit(queue.run())


if __name__ == "__main__":
    main()
