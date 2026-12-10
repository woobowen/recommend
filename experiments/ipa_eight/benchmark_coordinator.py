"""Run bounded IPA benchmark scenarios in one existing, exclusive GPU lease."""

import argparse
from dataclasses import dataclass
from collections import deque
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from experiments.experiment_e.run_job import snapshot

from .config import METHODS, units
from .run_queue import DATA, LOCKS, worker_env


BENCHMARK_ROOT = DATA / "benchmarks"
GIB = 1024 ** 3
PHASE_MARKERS = ("training_complete.json", "resume_complete.json", "evaluation.json")
ENVIRONMENT_KEYS = ("CUDA_VISIBLE_DEVICES", "CUDA_HOME", "LD_LIBRARY_PATH", "DS_ACCELERATOR",
                    "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TOKENIZERS_PARALLELISM",
                    "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "HF_HUB_OFFLINE",
                    "TRANSFORMERS_OFFLINE", "GRID_JOB_ID", "GRID_JOB_DIR")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append(path, data):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, allow_nan=False) + "\n")


def record(data):
    return {"monotonic_ns": time.monotonic_ns(), "unix_ns": time.time_ns(), **data}


def update_records(directory, name="updates.jsonl"):
    path = directory / name
    if not path.is_file():
        return []
    # A concurrent write can leave its last record incomplete until it flushes.
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines(keepends=True)
            if line.endswith("\n")]


def in_window(directory, start, end):
    return [row for row in update_records(directory) if row["phase"] == "measure"
            and start <= row["start_monotonic_ns"] <= row["end_monotonic_ns"] <= end]


def completions_between(children, start, end):
    return {child.worker: sum(start <= row["end_monotonic_ns"] <= end
                              for row in update_records(child.output) if row["phase"] == "measure")
            for child in children}


def proc_identity(pid):
    proc = Path("/proc") / str(pid)
    state = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    return {"pid": pid, "ppid": int(state[1]), "pgid": int(state[2]), "session": int(state[3]),
            "state": state[0], "start_ticks": int(state[19]), "uid": proc.stat().st_uid}


def proc_usage(process):
    proc = Path("/proc") / str(process.pid)
    try:
        identity = proc_identity(process.pid)
        if identity["start_ticks"] != process.identity["start_ticks"]:
            return {"pid": process.pid, "identity_changed": True}
        status = {}
        for line in (proc / "status").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in {"VmRSS", "VmHWM", "VmSwap", "Threads"}:
                status[key] = int(value.split()[0])
        ticks = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        reading = {**identity, **status, "cpu_ticks": int(ticks[11]) + int(ticks[12])}
        try:
            reading["io"] = {line.split(":")[0]: int(line.split(":")[1])
                             for line in (proc / "io").read_text().splitlines()
                             if line.split(":")[0] in {"read_bytes", "write_bytes", "rchar", "wchar"}}
        except (FileNotFoundError, ProcessLookupError, PermissionError) as error:
            # Linux may deny access after an exit has begun, before Popen reaps the PID.
            reading["io_unavailable"] = {"errno": error.errno, "kind": type(error).__name__}
        return reading
    except (FileNotFoundError, ProcessLookupError):
        return {"pid": process.pid, "exited_during_sample": True}


def host_counters(directory):
    cpu = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
    vm = {field: int(value) for field, value in
          (line.split() for line in Path("/proc/vmstat").read_text().splitlines())
          if field in {"pswpin", "pswpout", "oom_kill"}}
    dev = directory.stat().st_dev
    disk = next((parts[2:] for parts in
                 (line.split() for line in Path("/proc/diskstats").read_text().splitlines())
                 if parts[:2] == [str(os.major(dev)), str(os.minor(dev))]), [])
    usage = os.statvfs(directory)
    return {"cpu_ticks": cpu, "vmstat": vm, "output_diskstats": disk,
            "output_disk_free_bytes": usage.f_bavail * usage.f_frsize}


class ScenarioFailure(Exception):
    """A scenario ended early and the remaining scenarios may still be measured."""


class UnsafeToContinue(ScenarioFailure):
    """A host protection or provenance check stopped the sweep."""


@dataclass
class Process:
    worker: str
    stage: str
    process: subprocess.Popen
    identity: dict
    log: Path
    output: Path
    started_ns: int
    returncode: int | None = None

    @property
    def pid(self):
        return self.process.pid


class Coordinator:
    def __init__(self, args, plan, inventory, output, lease):
        self.args = args
        self.plan = plan
        self.inventory = inventory
        self.output = output
        self.lease = lease
        self.job = os.environ["GRID_JOB_ID"]
        self.active = {}
        self.scenario = None
        self.deadline = None
        self.last_sample = 0
        self.cpu_ticks = None
        self.exited = deque(maxlen=128)
        self.failures = []
        self.cancelled = None

    def event(self, event, **data):
        row = record({"event": event, "scenario": self.scenario, **data})
        append(self.output / "coordinator.jsonl", row)
        return row

    def launch(self, worker, stage, directory, gate=None, checkpoint=None, profile=None, origin=None):
        route = self.inventory[worker["unit"]]
        env = worker_env(route["route"], self.args.gpu)
        threads = str(self.threads)
        env.update(OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                   NUMEXPR_NUM_THREADS=threads, TF_NUM_INTRAOP_THREADS=threads, TF_NUM_INTEROP_THREADS="1",
                   TOKENIZERS_PARALLELISM="false")
        profile = profile or directory / "profile.json"
        argv = [route["assets"]["python"], "-B", "-m", "experiments.ipa_eight.benchmark_worker",
                stage, "--unit", worker["unit"], "--method", worker["method"], "--job", self.job,
                "--commit", self.args.commit, "--output", str(directory), "--profile", str(profile)]
        if gate:
            argv.extend(("--gate", str(gate)))
        if checkpoint:
            argv.extend(("--checkpoint-from", str(checkpoint)))
        if origin:
            argv.extend(("--checkpoint-origin", *origin))
        log = directory / f"{stage}.log"
        directory.mkdir(parents=True, exist_ok=True)
        now = time.monotonic_ns()
        with log.open("x", encoding="utf-8") as stream:
            process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, pass_fds=(self.lease.fileno(),))
        identity = proc_identity(process.pid)
        child = Process(worker["id"], stage, process, identity, log, directory, now)
        self.active[child.pid] = child
        self.event("launch", worker=child.worker, stage=stage, pid=child.pid,
                   started_monotonic_ns=now, identity=identity, argv=argv, log=str(log),
                   effective_environment={key: env[key] for key in ENVIRONMENT_KEYS if key in env})
        return child

    def poll(self):
        for pid, child in tuple(self.active.items()):
            code = child.process.poll()
            if code is None:
                continue
            child.returncode = code
            self.active.pop(pid)
            self.exited.append((pid, time.monotonic()))
            marker = PHASE_MARKERS[("train", "resume", "evaluate").index(child.stage)]
            suffix = ""
            if code:
                with child.log.open("rb") as stream:
                    stream.seek(max(0, child.log.stat().st_size - 64000))
                    suffix = stream.read().decode("utf-8", errors="replace")
            is_oom = "cuda out of memory" in suffix.lower() or "torch.cuda.OutOfMemoryError" in suffix
            present = (child.output / marker).is_file()
            self.event("exit", worker=child.worker, stage=child.stage, pid=pid, returncode=code,
                       marker=marker, marker_present=present, cuda_oom=is_oom,
                       elapsed_seconds=(time.monotonic_ns() - child.started_ns) / 1e9)
            if code or not present:
                self.failures.append({"worker": child.worker, "stage": child.stage, "returncode": code,
                                      "marker_present": present, "cuda_oom": is_oom, "log": str(child.log)})

    def sample(self, *, force=False, safety=True):
        now = time.monotonic_ns()
        if not force and now - self.last_sample < self.plan.get("sample_seconds", 1.0) * 1e9:
            return None
        self.last_sample = now
        try:
            gpu = snapshot(self.args.gpu)
        except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as error:
            self.event("sampling_error", error=repr(error))
            if force:
                raise UnsafeToContinue("Cannot verify selected GPU ownership") from error
            return None
        host = host_counters(self.output)
        ticks = host["cpu_ticks"]
        if self.cpu_ticks:
            deltas = [value - old for value, old in zip(ticks, self.cpu_ticks)]
            host["cpu_busy_fraction"] = ((sum(deltas) - deltas[3] - deltas[4]) / sum(deltas)
                                         if sum(deltas) else None)
        self.cpu_ticks = ticks
        active = [{"worker": process.worker, "stage": process.stage,
                   "started_monotonic_ns": process.started_ns, **proc_usage(process)}
                  for process in self.active.values()]
        sample = record({**gpu, **host, "sample_started_monotonic_ns": now,
                         "gpu_uuid": self.args.gpu, "scenario": self.scenario, "active": active})
        append(self.output / "resources.jsonl", sample)
        if safety:
            external = [app for app in gpu["apps"] if app["gpu_uuid"] == self.args.gpu
                        and int(app["pid"]) not in self.active]
            if external:
                now_seconds = time.monotonic()
                recently_reaped = {pid for pid, at in self.exited if now_seconds - at <= 2}
                external = [app for app in external
                            if int(app["pid"]) not in recently_reaped
                            or (Path("/proc") / app["pid"]).exists()]
            if external:
                raise UnsafeToContinue(f"Unowned compute process on selected GPU: {external}")
            avail_kib = int(gpu["host_memory"]["MemAvailable"].split()[0])
            if avail_kib * 1024 < self.plan.get("host_ram_floor_gib", 12) * GIB:
                raise UnsafeToContinue("Host available RAM below benchmark floor")
            if host["output_disk_free_bytes"] < self.plan.get("disk_floor_gib", 100) * GIB:
                raise UnsafeToContinue("Output disk free space below benchmark floor")
        return sample

    def tick(self, *, strict=True, deadline=None):
        self.poll()
        if self.cancelled is not None:
            raise UnsafeToContinue(f"Coordinator interrupted by signal {self.cancelled}")
        if time.monotonic() >= (deadline if deadline is not None else self.deadline):
            raise ScenarioFailure("Scenario deadline expired")
        self.sample()
        if strict and self.failures:
            raise ScenarioFailure("Worker stage failed")
        time.sleep(0.10)

    def signal_child(self, child, signum):
        try:
            fd = os.pidfd_open(child.pid)
        except ProcessLookupError:
            return
        try:
            try:
                current = proc_identity(child.pid)
            except FileNotFoundError:
                return
            if any(current[k] != child.identity[k] for k in ("pid", "start_ticks", "uid", "pgid", "session")):
                raise UnsafeToContinue(f"Worker identity changed before signal: {child.pid}")
            signal.pidfd_send_signal(fd, signum)
            self.event("cleanup_signal", worker=child.worker, stage=child.stage, pid=child.pid,
                       signal=int(signum), identity=current)
        except ProcessLookupError:
            pass
        finally:
            os.close(fd)

    def stop(self, children):
        for child in children:
            if child.pid in self.active:
                (child.output / "gate" / "stop").touch()
                self.event("stop_after_update", worker=child.worker, pid=child.pid)

    def cleanup(self):
        self.poll()
        for signum, grace in ((signal.SIGTERM, 8), (signal.SIGKILL, 7)):
            if not self.active:
                break
            for child in tuple(self.active.values()):
                self.signal_child(child, signum)
            end = time.monotonic() + grace
            while self.active and time.monotonic() < end:
                self.poll()
                time.sleep(0.1)
        if self.active:
            raise UnsafeToContinue("Could not reap all direct benchmark worker processes")

    def settle(self, *, safety=True):
        # The detached runner owns this session. Other jobs and GUI GPU contexts are untouched.
        deadline = time.monotonic() + 8
        session, group = os.getsid(0), os.getpgrp()
        while True:
            members = []
            for entry in Path("/proc").iterdir():
                if not entry.name.isdecimal() or int(entry.name) == os.getpid():
                    continue
                try:
                    member = proc_identity(int(entry.name))
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    continue
                if member["session"] == session and member["pgid"] == group:
                    members.append(member)
            if not members:
                sample = self.sample(force=True, safety=safety)
                if not any(app["gpu_uuid"] == self.args.gpu for app in sample["apps"]):
                    self.event("session_clear")
                    return
            self.event("session_draining", members=members)
            if time.monotonic() >= deadline:
                raise UnsafeToContinue("Benchmark process session still has members after bounded drain")
            time.sleep(0.5)

    def train(self, workers, directory, scenario):
        children = []
        ready_by = min(self.deadline, time.monotonic() + scenario["ready_timeout_seconds"])
        start_file = directory / "training-start"
        for worker in workers:
            root = directory / worker["id"]
            gate = root / "gate"
            gate.mkdir(parents=True)
            # One atomic release for all processes, with independent stop controls.
            (gate / "start").symlink_to(start_file)
            atomic(root / "profile.json", worker["profile"])
            children.append(self.launch(worker, "train", root, gate=gate))
            spacing_end = time.monotonic() + scenario.get("launch_gap_seconds", 0.5)
            while time.monotonic() < spacing_end:
                self.tick(deadline=ready_by)
        while not all((child.output / "ready.json").is_file() for child in children):
            self.tick(deadline=ready_by)
        self.tick(deadline=ready_by)
        if any(child.pid not in self.active for child in children):
            raise ScenarioFailure("A worker left before the common training gate")
        released = time.monotonic_ns()
        start_file.touch(exist_ok=False)
        self.event("training_gate_released", release_monotonic_ns=released,
                   workers=[child.worker for child in children], directory=str(directory))
        first_steps = {}
        while len(first_steps) != len(children):
            for child in children:
                if child.worker not in first_steps:
                    first = next((row for row in update_records(child.output, "step_starts.jsonl")
                                  if row["phase"] == "measure"), None)
                    if first is not None:
                        first_steps[child.worker] = first["start_monotonic_ns"]
            if len(first_steps) != len(children):
                self.tick()
        started = max(first_steps.values())
        self.event("measurement_start", start_monotonic_ns=started, first_steps=first_steps,
                   workers=[child.worker for child in children], directory=str(directory))
        return children, started

    def wait(self, children, *, strict=True):
        while any(child.pid in self.active for child in children):
            self.tick(strict=strict)
        if strict and self.failures:
            raise ScenarioFailure("Worker stage failed")

    def close_window(self, children, start, end, kind):
        counts = {child.worker: len(in_window(child.output, start, end)) for child in children}
        self.event("measurement_end", kind=kind, start_monotonic_ns=start, end_monotonic_ns=end,
                   completed_updates=counts)
        return counts

    def grid_pressure(self, scenario, directory, children, start):
        while True:
            self.tick()
            now = time.monotonic_ns()
            if any(child.pid not in self.active for child in children):
                raise ScenarioFailure("GRID worker exited before a complete common measurement window")
            if now - start >= scenario["min_measure_seconds"] * 1e9 and all(
                    len(in_window(child.output, start, now)) >= scenario["min_measure_updates"]
                    for child in children):
                break
        self.close_window(children, start, now, "grid_training")
        self.stop(children)
        self.wait(children)
        self.settle()
        checked = set()
        for worker in scenario["workers"]:
            variant = (worker["unit"], worker["method"])
            if variant in checked:
                continue
            checked.add(variant)
            root = directory / worker["id"]
            self.wait([self.launch(worker, "resume", root)])
            self.wait([self.launch(worker, "evaluate", root)])
            self.settle()

    def anchor(self, scenario, directory, children, start):
        self.wait(children)
        child = children[0]
        measured = [row for row in update_records(child.output) if row["phase"] == "measure"]
        if not measured:
            raise ScenarioFailure("Anchor has no measured updates")
        counts = self.close_window(children, start, measured[-1]["end_monotonic_ns"], "anchor_training")
        if counts[child.worker] < scenario["min_measure_updates"]:
            raise ScenarioFailure("Anchor completed too few full steps inside the common window")
        if scenario.get("anchor_evaluate", False):
            self.settle()
            self.wait([self.launch(scenario["workers"][0], "evaluate", child.output)])

    def evaluation_with_peers(self, worker, directory, checkpoint, peers, *, label, origin=None):
        evaluator = self.launch(worker, "evaluate", directory, checkpoint=checkpoint,
                                profile=checkpoint / "profile.json", origin=origin)
        failure_count = len(self.failures)
        while evaluator.pid in self.active:
            self.tick(strict=False)
            if any(child.pid not in self.active for child in peers):
                raise ScenarioFailure("GRID peer did not remain active through LLaMA evaluation")
        ended = time.monotonic_ns()
        # Completion counts use update end times so a peer update spanning the
        # evaluator start still contributes its actual committed work.
        peer_updates = completions_between(peers, evaluator.started_ns, ended)
        native_window_path = directory / "native_validation_window.json"
        native_window = read_json(native_window_path) if native_window_path.is_file() else None
        native_peer_updates = (completions_between(peers, native_window["start_monotonic_ns"],
                                                   native_window["end_monotonic_ns"])
                               if native_window else None)
        self.event("mixed_evaluation", label=label, evaluator=evaluator.pid, returncode=evaluator.returncode,
                   start_monotonic_ns=evaluator.started_ns, end_monotonic_ns=ended,
                   peer_workers=[child.worker for child in peers], output=str(directory),
                   peer_updates=peer_updates, native_window=native_window,
                   native_peer_updates=native_peer_updates)
        direct_exit_ok = len(self.failures) == failure_count
        if direct_exit_ok and (not native_window or not all(peer_updates.values())):
            raise ScenarioFailure("Direct evaluation lacks timed native generation or actual GRID progress")
        return direct_exit_ok

    def mixed(self, scenario, directory, children, start):
        llama = next(child for child in children if child.worker == self.llama["id"])
        grids = [child for child in children if child is not llama]
        while llama.pid in self.active:
            self.tick()
            if any(child.pid not in self.active for child in grids):
                raise ScenarioFailure("GRID peer exited during mixed LLaMA training")
        measured = [row for row in update_records(llama.output) if row["phase"] == "measure"]
        if not measured:
            raise ScenarioFailure("LLaMA completed no measured updates")
        counts = self.close_window(children, start, measured[-1]["end_monotonic_ns"], "mixed_training")
        if counts[llama.worker] < scenario["min_measure_updates"] or any(not counts[w.worker] for w in grids):
            raise ScenarioFailure("Insufficient completed updates inside the mixed training window")
        self.event("mixed_training_complete", workers=counts)
        self.wait([self.launch(self.llama, "resume", llama.output)])
        direct = self.evaluation_with_peers(self.llama, directory / "direct-evaluation", llama.output,
                                            grids, label="direct")
        self.stop(grids)
        self.wait(grids, strict=direct)
        self.settle()
        evaluation_oom = any(row["stage"] == "evaluate" and row["cuda_oom"] for row in self.failures)
        if not direct and evaluation_oom and scenario.get("allow_staggered_eval", False):
            self.event("mixed_staggered_evaluation_begin")
            evaluator = self.launch(self.llama, "evaluate", directory / "staggered-evaluation",
                                    checkpoint=llama.output, profile=llama.output / "profile.json")
            self.wait([evaluator], strict=False)
            self.settle()
            restored = {}
            if evaluator.returncode == 0 and (evaluator.output / "evaluation.json").is_file():
                for child in grids:
                    peer = next(worker for worker in scenario["workers"] if worker["id"] == child.worker)
                    if not (child.output / "training_complete.json").is_file():
                        raise ScenarioFailure("GRID did not save before staggered LLaMA evaluation")
                    resume = self.launch(peer, "resume", child.output)
                    self.wait([resume], strict=False)
                    restored[child.worker] = (resume.returncode == 0
                                              and (child.output / "resume_complete.json").is_file())
                    self.settle()
            self.event("mixed_staggered_evaluation_end", evaluator_returncode=evaluator.returncode,
                       evaluation_complete=(evaluator.output / "evaluation.json").is_file(),
                       grid_restored=restored, complete=len(restored) == len(grids) and all(restored.values()))
        if not direct:
            raise ScenarioFailure("Direct mixed LLaMA evaluation failed")

    def evaluation_after_train_oom(self, scenario, directory):
        anchor = self.output / scenario["llama_anchor"]
        origin = None
        previous = getattr(self.args, "previous_job", None)
        if not anchor.exists() and previous:
            job_dir = Path(os.environ["GRID_JOB_DIR"]).parent / previous
            status, req = (read_json(job_dir / name) for name in ("status.json", "request.json"))
            if not status["cleanup"]["verified"] or req["job_id"] != previous:
                raise UnsafeToContinue("Earlier job did not verify process cleanup")
            origin = [previous, req["capture_version"]]
            anchor = BENCHMARK_ROOT / previous / scenario["llama_anchor"]
        checkpoints = [path.parent for path in anchor.glob("*/training_complete.json")
                       if read_json(path).get("checkpoint")]
        if len(checkpoints) != 1:
            self.event("mixed_independent_evaluation_unavailable", anchor=str(anchor))
            return
        prior_failures, self.failures = self.failures, []
        try:
            peers = [worker for worker in scenario["workers"] if worker["id"] != self.llama["id"]]
            attempt = directory / "evaluation-after-train-oom"
            children, started = self.train(peers, attempt, scenario)
            while not all(completions_between(children, started, time.monotonic_ns()).values()):
                self.tick()
            direct = self.evaluation_with_peers(self.llama, attempt / "direct-evaluation", checkpoints[0],
                                                children, label="direct_after_train_oom", origin=origin)
            self.stop(children)
            self.wait(children, strict=direct)
            self.settle()
        finally:
            self.failures = prior_failures + self.failures

    def run_scenario(self, scenario):
        self.scenario = scenario["id"]
        directory = self.output / self.scenario
        directory.mkdir()
        atomic(directory / "scenario.json", scenario)
        self.failures = []
        self.threads = scenario["threads"]
        self.deadline = time.monotonic() + scenario["run_timeout_seconds"]
        self.last_sample = 0
        self.event("scenario_start", scenario_path=str(directory))
        self.sample(force=True)
        kind = scenario["lifecycle"]
        if kind == "mixed":
            self.llama = next(w for w in scenario["workers"] if self.inventory[w["unit"]]["route"] == "llama")
        outcome, reason = "completed", None
        try:
            children, started = self.train(scenario["workers"], directory, scenario)
            if kind == "grid":
                self.grid_pressure(scenario, directory, children, started)
            elif kind == "mixed":
                self.mixed(scenario, directory, children, started)
            else:
                self.anchor(scenario, directory, children, started)
        except UnsafeToContinue:
            raise
        except ScenarioFailure as error:
            outcome, reason = "failed", str(error)
            train_oom = kind == "mixed" and any(
                row["stage"] == "train" and row["cuda_oom"] for row in self.failures)
            self.event("scenario_failure", reason=reason, failed_stages=self.failures)
            self.cleanup()
            self.settle()
            if train_oom and "llama_anchor" in scenario:
                try:
                    self.evaluation_after_train_oom(scenario, directory)
                except UnsafeToContinue:
                    raise
                except ScenarioFailure as fallback:
                    self.event("mixed_independent_evaluation_failed", reason=str(fallback))
        finally:
            self.cleanup()
        self.settle()
        result = self.event("scenario_result", outcome=outcome, reason=reason, failed_stages=self.failures)
        atomic(directory / "result.json", result)
        return outcome == "completed"


def validate(plan, inventory):
    names = set()
    if plan["schema"] != 1 or not plan["scenarios"]:
        raise ValueError("Expected benchmark plan schema 1 with nonempty scenarios")
    if not 0.5 <= plan.get("sample_seconds", 1.0) <= 5:
        raise ValueError("Telemetry period must be between 0.5 and 5 seconds")
    for scene in plan["scenarios"]:
        name = scene["id"]
        if not re.fullmatch("[a-z0-9][a-z0-9-]+", name) or name in names:
            raise ValueError(f"Invalid or duplicate scenario id: {name}")
        if scene.get("llama_anchor") is not None and scene["llama_anchor"] not in names:
            raise ValueError(f"Missing preceding LLaMA anchor for {name}")
        names.add(name)
        workers = scene["workers"]
        routes = [inventory[worker["unit"]]["route"] for worker in workers]
        kind = scene["lifecycle"]
        if ((kind == "anchor" and len(workers) != 1)
                or (kind == "grid" and (len(workers) not in (8, 12, 16) or set(routes) != {"grid"}))
                or (kind == "mixed" and sorted(routes) != ["grid", "grid", "llama"])
                or kind not in {"anchor", "grid", "mixed"}):
            raise ValueError(f"Invalid lifecycle and worker composition in {name}")
        if (not 1 <= scene["threads"] <= 8 or not 0 <= scene.get("launch_gap_seconds", 0.5) <= 15
                or not 1 <= scene["ready_timeout_seconds"] < scene["run_timeout_seconds"]
                or not 1 <= scene["min_measure_updates"] or scene.get("min_measure_seconds", 0) < 0):
            raise ValueError(f"Invalid CPU, startup or measurement budget in {name}")
        worker_ids = [worker["id"] for worker in workers]
        if len(set(worker_ids)) != len(workers) or not all(
                re.fullmatch("[a-z0-9][a-z0-9-]*", wid) for wid in worker_ids):
            raise ValueError(f"Invalid or duplicate worker ids in {name}")
        for worker in workers:
            profile = worker["profile"]
            if (worker["method"] not in METHODS or inventory[worker["unit"]].get("blocked")
                    or not 1 <= profile["warmup_updates"] < profile["max_updates"]
                    or not 1 <= profile["evaluation_rows"]):
                raise ValueError(f"Invalid worker profile in {name}: {worker}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--scenarios", nargs="+")
    parser.add_argument("--previous-job")
    args = parser.parse_args()
    if not re.fullmatch(r"GPU-[0-9a-f-]{36}", args.gpu) or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        parser.error("Coordinator requires exactly the requested physical CUDA UUID")
    if not re.fullmatch("[0-9a-f]{40}", args.commit):
        parser.error("Coordinator requires a full immutable Git commit")
    if args.previous_job and not re.fullmatch(r"ipa-eight-bench-[a-z0-9-]+", args.previous_job):
        parser.error("invalid earlier benchmark job ID")
    if not (os.getsid(0) == os.getpid() == os.getpgrp()):
        parser.error("Coordinator must be the detached runner's session leader")
    inventory = units()
    plan = read_json(args.plan)
    validate(plan, inventory)
    selected = [scene for scene in plan["scenarios"] if not args.scenarios or scene["id"] in args.scenarios]
    if args.scenarios and {scene["id"] for scene in selected} != set(args.scenarios):
        parser.error("Unknown benchmark scenario")
    job = os.environ["GRID_JOB_ID"]
    output = BENCHMARK_ROOT / job
    output.mkdir(parents=True)
    (Path(os.environ["GRID_JOB_DIR"]) / "output" / "ipa-benchmark").symlink_to(output, target_is_directory=True)
    atomic(output / "plan.json", plan)
    with (LOCKS / f"{args.gpu}.lock").open("a") as lease:
        coordinator = Coordinator(args, plan, inventory, output, lease)
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            coordinator.event("gpu_lease_blocked", gpu_uuid=args.gpu)
            return 1
        coordinator.event("gpu_lease_acquired", gpu_uuid=args.gpu, selected=[s["id"] for s in selected],
                          commit=args.commit, job=job, output=str(output), boot_id=
                          Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                          proc_ticks_per_second=os.sysconf("SC_CLK_TCK"))
        def cancel(signum, _frame):
            coordinator.cancelled = signum
        signal.signal(signal.SIGTERM, cancel)
        signal.signal(signal.SIGINT, cancel)
        failed = []
        try:
            for scenario in selected:
                if not coordinator.run_scenario(scenario):
                    failed.append(scenario["id"])
        except UnsafeToContinue as error:
            coordinator.event("sweep_stopped", reason=str(error), failed=failed)
            raise
        finally:
            coordinator.cleanup()
        coordinator.event("benchmark_finished", failed=failed)
        return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
