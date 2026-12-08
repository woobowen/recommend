"""Run the two Experiment E routes as independent stages under the existing runner."""

import argparse
from collections import Counter
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

from run_job import ROOT, command, snapshot

DATA_ROOT = Path("/data/bwwu/experiment-e-prep")
ROUTES = ("grid", "llama")
CHECK_MODES = ("joint-check", "dual-check")
CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")


def write_json(path, obj):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def append(path, obj):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


@dataclass
class Stage:
    kind: str
    label: str
    step: int
    path: Path
    extra: tuple
    timeout: int
    queued_at: float


@dataclass
class Worker:
    phase: Stage
    process: subprocess.Popen
    launch_at: float
    deadline: float
    timed_out: bool = False
    kill_at: float = 0


class Route:
    def __init__(self, route, mode, device, output, job_id):
        self.name, self.mode, self.device, self.job_id = route, mode, device, job_id
        self.root = output / route
        self.root.mkdir()
        self.config_path = ROOT / f"{route}.json"
        raw = read_json(self.config_path)
        self.config = dict(raw, **raw[mode])
        self.python = read_json(ROOT / raw["asset_file"])["python"]
        self.axis_sha = file_sha(ROOT / raw["validation_axis_file"])
        self.best = self.last = self.selection = self.worker = self.pending = None
        self.step = 0
        self.exit_code = None
        self.compute_seconds = Counter()
        self.queue_seconds = Counter()
        self.enqueue("train")

    def record(self, event, **extra):
        now = time.time()
        append(self.root / "events.jsonl", {"event": event, "unix": now, **extra})
        worker = self.worker
        stage = worker.phase if worker else self.pending
        state = {**extra, "job_id": self.job_id, "route": self.name, "device": self.device,
                 "mode": self.mode, "unix": now, "event": event, "exit_code": self.exit_code,
                 "step_at_boundary": self.step, "target_steps": self.config["updates"],
                 "phase": stage.kind if stage else None, "stage_path": str(stage.path) if stage else None,
                 "pid": worker.process.pid if worker else None, "best": self.best, "last": self.last,
                 "stage_wall_seconds": self.compute_seconds, "queue_seconds": self.queue_seconds}
        write_json(self.root / "status.json", state)

    def enqueue(self, kind):
        extra = ()
        step = self.step
        if kind == "train":
            step = (min(self.step + self.config["validate_every"], self.config["updates"])
                    if self.name == "llama" else self.config["updates"])
            label = f"train-{step:06d}" if self.name == "llama" else "train"
            if self.name == "llama":
                extra = ("--stop-after", str(step), "--previous-step", str(self.step))
                if self.last:
                    extra += ("--resume", self.last["checkpoint"], "--selection", str(self.selection))
        elif kind == "validation":
            label = f"validation-{step:06d}"
            extra = ("--selection-validation", "--checkpoint", self.last["checkpoint"],
                     "--expected-step", str(step))
        else:
            label = "evaluation"
            step = self.best["step"]
            extra = ("--checkpoint", self.best["checkpoint"], "--expected-step", str(step))
        self.pending = Stage(kind, label, step, self.root / label, extra,
                             self.config["stage_timeout_seconds"][kind], time.monotonic())
        self.record("waiting_for_device", label=label, stage_step=step)

    def launch(self, lease):
        phase = self.pending
        argv = command("train.py" if phase.kind == "train" else "evaluate.py",
                       self.config_path, self.mode, phase.path, phase.extra, python=self.python)
        if self.mode == "formal":
            argv.append("--authorize-formal")
        checkpoint = self.best if phase.kind == "evaluation" else self.last
        if checkpoint and file_sha(Path(checkpoint["checkpoint"])) != checkpoint["sha256"]:
            raise ValueError(f"{phase.label} checkpoint differs from committed SHA-256")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.device
        env.pop("E_CAPACITY_SYNC", None)
        env.pop("E_CAPACITY_REPLICA", None)
        if self.name == "grid":
            for key in ("CUDA_HOME", "LD_LIBRARY_PATH", "DS_ACCELERATOR"):
                env.pop(key, None)
            env.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", TF_CPP_MIN_LOG_LEVEL="2")
        with (self.root / f"{phase.label}.log").open("x") as log:
            process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, pass_fds=(lease.fileno(),))
        tick = time.monotonic()
        self.pending = None
        self.worker = Worker(phase, process, tick, tick + phase.timeout)
        self.queue_seconds[phase.kind] += tick - phase.queued_at
        self.record("stage_started", label=phase.label, stage_step=phase.step, argv=argv,
                    effective_env={key: env[key] for key in (
                        "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "LD_LIBRARY_PATH", "DS_ACCELERATOR",
                        "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE") if key in env})

    def fail(self, reason, code=1):
        self.exit_code = code or 1
        self.record("route_failed", reason=reason)
        self.pending = None

    def write_selected(self):
        write_json(self.root / "selected.json", {"job_id": self.job_id, "route": self.name,
                   "metric": self.config["select_metric"], "axis_sha256": self.axis_sha,
                   "best": self.best, "last": self.last})

    def finish_phase(self, phase):
        if phase.kind == "train":
            completed = read_json(phase.path / "completed.json")
            path = phase.path / "last.pt"
            if completed["updates"] != phase.step or not path.is_file():
                raise ValueError("Training exit has inconsistent checkpoint or completed step")
            self.last = {"step": phase.step, "checkpoint": str(path), "sha256": file_sha(path)}
            self.step = phase.step
            if self.name == "grid":
                self.best = completed["best"]
                if not (0 < self.best["step"] <= self.step) or not Path(self.best["checkpoint"]).is_file():
                    raise ValueError("GRID selected checkpoint or step is missing")
                self.best["sha256"] = file_sha(Path(self.best["checkpoint"]))
                self.write_selected()
                self.enqueue("evaluation")
            else:
                if completed["best"] != self.best:
                    raise ValueError("LLaMA segment disagrees with issued best checkpoint")
                self.enqueue("validation")
        elif phase.kind == "validation":
            receipt = read_json(phase.path / "effective.json")
            summary = read_json(phase.path / "summary.json")
            if (set(summary) != {"Normal"} or receipt["split"] != "validation"
                    or receipt["step"] != self.step or receipt["checkpoint"] != self.last["checkpoint"]
                    or receipt["validation_axis_sha256"] != self.axis_sha
                    or summary["Normal"]["users"] != self.config["validation_rows"]):
                raise ValueError("LLaMA score does not bind the fixed Normal axis and current checkpoint")
            metric = self.config["select_metric"]
            score = summary["Normal"][metric]
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid native beam selection score")
            previous = self.best
            if previous is None or score > previous["score"]:
                self.best = {**self.last, "score": score}
            self.selection = self.root / f"selection-{self.step:06d}.json"
            write_json(self.selection, {"job_id": self.job_id, "route": self.name,
                       "last": self.last, "best": self.best, "previous_best": previous,
                       "metric": metric, "score": score, "axis_sha256": self.axis_sha,
                       "metrics": str(phase.path / "summary.json")})
            self.record("selection_committed", metric=metric, score=score, best=self.best)
            if self.step == self.config["updates"]:
                self.write_selected()
                self.enqueue("evaluation")
            else:
                self.enqueue("train")
        else:
            evidence = read_json(phase.path / "effective.json")
            summary = read_json(phase.path / "summary.json")
            split = "test" if self.mode == "formal" else "validation"
            if (set(summary) != set(CONDITIONS) or evidence["split"] != split
                    or evidence["checkpoint"] != self.best["checkpoint"]
                    or evidence["step"] != self.best["step"]):
                raise ValueError("Five-condition evaluation result differs from selected checkpoint")
            self.exit_code = 0
            self.record("route_completed", summary=str(phase.path / "summary.json"))

    def poll(self):
        worker = self.worker
        if worker is None:
            return
        phase = worker.phase
        code = worker.process.poll()
        tick = time.monotonic()
        if code is None:
            if tick >= worker.deadline and not worker.timed_out:
                worker.timed_out = True
                worker.kill_at = tick + 15
                self.record("stage_timeout", label=phase.label)
                worker.process.terminate()
            elif worker.timed_out and tick >= worker.kill_at:
                worker.process.kill()
            return
        self.compute_seconds[phase.kind] += tick - worker.launch_at
        self.record("stage_exited", label=phase.label, code=code)
        self.worker = None
        if code or worker.timed_out:
            self.fail(f"{phase.label} exited {code}; timed_out={worker.timed_out}", code or 124)
            return
        try:
            self.finish_phase(phase)
        except Exception as exc:
            self.fail(f"{phase.label} acceptance failed: {type(exc).__name__}: {exc}")


def gpu_app_pids(sample, device):
    return {int(app["pid"]) for app in sample["apps"] if app["gpu_uuid"] == device}


def serve(mode, placement, output, job_id):
    devices = sorted(set(placement.values()))
    leases = {}
    routes = {}
    unknown_pids = {}
    try:
        for device in devices:
            lease = (DATA_ROOT / f"{device}.lock").open("a")
            leases[device] = lease
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight = snapshot(devices)
        write_json(output / "joint-preflight.json", preflight)
        if any(gpu_app_pids(preflight, device) for device in devices):
            raise RuntimeError("Requested device already hosts a compute process")
        for name, device in placement.items():
            routes[name] = Route(name, mode, device, output, job_id)
        write_json(output / "joint.json", {"job_id": job_id, "mode": mode, "placement": placement,
                   "unix": time.time(), "pid": os.getpid(), "argv": list(os.sys.argv)})
        while any(route.exit_code is None for route in routes.values()):
            for route in routes.values():
                route.poll()
            active = {name: route.worker.process.pid for name, route in routes.items() if route.worker}
            try:
                resources = snapshot(devices)
            except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as exc:
                append(output / "joint-events.jsonl",
                       {"event": "gpu_telemetry_unavailable", "unix": time.time(), "error": str(exc)})
                resources = None
            if resources is not None:
                append(output / "gpu.jsonl", {**resources, "running": active})
            for device in list(leases):
                group = [route for route in routes.values() if route.device == device]
                if all(route.exit_code is not None for route in group):
                    leases.pop(device).close()
                    continue
                busy = {route.worker.process.pid for route in group if route.worker}
                parents = gpu_app_pids(resources, device) if resources else set()
                unexpected = parents - busy
                if resources is not None and unexpected != unknown_pids.get(device, set()):
                    append(output / "joint-events.jsonl", {
                        "event": "unowned_gpu_process_change", "unix": time.time(), "device": device,
                        "unowned_pids": sorted(unexpected), "owned_worker_pids": sorted(busy),
                    })
                    unknown_pids[device] = unexpected
                waiting = sorted((route for route in group if route.pending and route.exit_code is None),
                                 key=lambda route: {"evaluation": 0, "validation": 1, "train": 2}[
                                     route.pending.kind])
                for route in waiting:
                    phase = route.pending
                    queue_age = time.monotonic() - phase.queued_at
                    if queue_age >= route.config["queue_timeout_seconds"]:
                        route.fail(f"{phase.label} timed out waiting for device; unowned_pids={sorted(unexpected)}")
                        continue
                    if resources is None or unexpected:
                        break
                    exclusive = phase.kind != "train"
                    if exclusive and (busy or parents):
                        break
                    if any(peer.worker and peer.worker.phase.kind != "train" for peer in group):
                        break
                    try:
                        route.launch(leases[device])
                    except (OSError, ValueError) as exc:
                        route.fail(f"{phase.label} failed to spawn: {exc}")
                    if route.worker:
                        busy.add(route.worker.process.pid)
                    if exclusive:
                        break
            time.sleep(2)
        write_json(output / "joint-completed.json", {name: route.exit_code for name, route in routes.items()})
        return int(any(route.exit_code for route in routes.values()))
    finally:
        # The parent runner owns this session and cleans up descendants on fatal supervisor failure.
        for lease in leases.values():
            lease.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=(*CHECK_MODES, "formal"))
    parser.add_argument("--grid-gpu", required=True)
    parser.add_argument("--llama-gpu", required=True)
    parser.add_argument("--authorize-formal", action="store_true")
    args = parser.parse_args()
    if args.mode == "formal" and not args.authorize_formal:
        parser.error("formal joint launch requires explicit authorization")
    placement = {name: getattr(args, f"{name}_gpu") for name in ROUTES}
    same = args.grid_gpu == args.llama_gpu
    if (args.mode == "joint-check" and not same) or (args.mode == "dual-check" and same):
        parser.error("joint-check uses one device and dual-check uses two")
    if not all(value.startswith("GPU-") and len(value) == 40 and
               all(ch in "0123456789abcdef-" for ch in value[4:]) for value in placement.values()):
        parser.error("both devices must be expressed as physical GPU UUIDs")
    output = Path(os.environ["GRID_JOB_DIR"]) / "output"
    raise SystemExit(serve(args.mode, placement, output, os.environ["GRID_JOB_ID"]))


if __name__ == "__main__":
    main()
