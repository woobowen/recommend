"""Continue one authorized formal plan with two independent Beauty runner jobs."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from lc_rec.beauty_history_attention.formal import GPU_IDS, SERVER_ROOT as BEAUTY_ROOT, check_runner, resources, runner
from lc_rec.beauty_history_attention.identity import require, sha
from lc_rec.beauty_history_attention.prediction_store import atomically_write_json, fsync_dir, read_json

from . import launch
from .formal_budget import TERMINAL, clean_terminal, job_id, limits_at, request_digest
from .formal_gate import formal_gate

STAGES = ("train", "evaluation")
PACKAGE = "lc_rec.beauty_llama_ed.chain"
CONFIG = launch.ROOT / "lc_rec/beauty_llama_ed/config.json"
POLL_SECONDS = 20


def utc():
    return datetime.now(timezone.utc).isoformat()


def brief(status):
    keys = ("job_id", "status", "exit_code", "received_at", "started_at", "ended_at", "request_sha256",
            "supervisor_alive", "worker_alive", "workgroup_live", "cleanup_verified", "error")
    return {key: status[key] for key in keys if key in status}


def inspect(output, stage, attempt):
    identifier = job_id(output, stage, attempt)
    job = launch.RUNNER_JOBS / identifier
    if not (job / "request.json").exists():
        require(not any((job / file).exists() for file in ("accepted.json", "status.json", "attempt.json")),
                "runner evidence without an immutable request")
        return None
    spec = read_json(output / (identifier + ".json"))
    plan_path = output / "chain/plan.json"
    require({"path": str(plan_path), "sha256": sha(plan_path)} in spec["inputs"],
            f"runner request belongs to a different persisted chain plan: {identifier}")
    expected = request_digest(spec)
    require(request_digest(read_json(job / "request.json")) == expected,
            f"runner request differs from the persisted chain request: {identifier}")
    if not (job / "accepted.json").exists():
        require(not (job / "status.json").exists() and not (job / "attempt.json").exists(),
                f"runner evidence without an acceptance: {identifier}")
        return None
    accepted = read_json(job / "accepted.json")
    require(accepted["request_sha256"] == expected and accepted["runner_sha256"] == sha(launch.RUNNER),
            f"runner acceptance binding differs: {identifier}")
    observed = runner("query", job)
    require(observed["job_id"] == identifier and observed["request_sha256"] == expected,
            f"runner query binding differs: {identifier}")
    return observed


def stage_arguments(plan, stage, attempt):
    return argparse.Namespace(phase="formal", scope="formal", stage=stage, attempt=attempt,
                              output=Path(plan["output"]), commit=plan["commit"], gpu=plan["gpu"],
                              formal_gate=Path(plan["formal_gate"]),
                              formal_gate_sha256=plan["formal_gate_sha256"], submit=True)


def validate_plan(plan, output):
    require(plan["schema"] == 1 and plan["output"] == str(output)
            and plan["commit"] == launch.ROOT.name and Path.cwd() == launch.ROOT,
            "formal chain requires its canonical commit-named deployment")
    require(sha(launch.ROOT / "SOURCE.sha256") == plan["source_manifest_sha256"], "chain source manifest drift")
    require(plan["gpu"] in GPU_IDS, "unknown approved physical GPU identity")
    check_runner()
    formal_gate(launch.ROOT, plan["commit"], Path(plan["formal_gate"]), plan["formal_gate_sha256"],
                required=True, output=output, gpu=plan["gpu"])


def verify_training(output, plan):
    from .pipeline import verify_formal_selection, verify_handoff_assets

    receipt = verify_formal_selection(output, CONFIG, plan["commit"])
    verify_handoff_assets(CONFIG)
    return receipt


def verify_evaluation(output, plan, job_id):
    receipt = read_json(output / "complete.json")
    require(receipt["status"] == "COMPLETE" and receipt["source_commit"] == plan["commit"]
            and receipt["job_id"] == job_id and all(receipt[key] == sha(output / member) for key, member in (
                ("train", "training/complete.json"), ("generation", "generation/final/completion.json"),
                ("metrics", "metrics/completion.json"), ("comparison", "comparison/completion.json"))),
            "evaluation completion is incomplete or drifted")
    return receipt


def prepare_submission(plan, folder, stage, attempt):
    args = stage_arguments(plan, stage, attempt)
    spec = launch.request(args)
    identifier = job_id(args.output, stage, attempt)
    require(spec["job_id"] == identifier, "chain and launcher job IDs differ")
    plan_path = folder / "plan.json"
    spec["inputs"].append(dict(path=str(plan_path), sha256=sha(plan_path)))
    if stage == "evaluation":
        selected = args.output / "training" / "complete.json"
        spec["inputs"].append(dict(path=str(selected), sha256=sha(selected)))
    request_path = args.output / (identifier + ".json")
    if request_path.exists():
        require(read_json(request_path) == spec, f"immutable prepared request drift: {identifier}")
    else:
        atomically_write_json(request_path, spec)
    return request_path


def failure_code(status):
    if status["status"] == "TIMED_OUT":
        return 124
    code = status.get("exit_code")
    if type(code) is not int or code == 0:
        return 2
    return 128 - code if code < 0 else code


def gpu_retry_seconds():
    return limits_at(CONFIG.with_name("formal_limits.json"))["monitor_seconds"]


class GPUOccupied(RuntimeError):
    pass


def shared_gpu_lock_available(uuid):
    path = BEAUTY_ROOT / f"gpu-{GPU_IDS[uuid]}.lock"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return True
    with os.fdopen(fd, "r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def submit(plan, folder, stage, attempt):
    output = Path(plan["output"])
    with (folder / "transition.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "stop.json").exists():
            return None
        observed = inspect(output, stage, attempt)
        if observed is not None:
            return observed
        request_path = prepare_submission(plan, folder, stage, attempt)
        card = resources(plan["gpu"])
        atomically_write_json(folder / f"{stage}-r{attempt}.resources.json", card)
        if card["compute"] or int(card["gpu"][4]) >= 100:
            raise GPUOccupied("selected physical GPU is occupied")
        if not shared_gpu_lock_available(plan["gpu"]):
            raise GPUOccupied("shared Beauty GPU lock is occupied")
        try:
            runner("submit", launch.RUNNER_JOBS, request_path)
        except (subprocess.SubprocessError, ValueError, OSError):
            # A failed response can arrive after the durable runner acceptance.
            if inspect(output, stage, attempt) is None:
                raise
        observed = inspect(output, stage, attempt)
        require(observed is not None, "runner returned without a durable acceptance")
        return observed


class Chain:
    """One controller owns transitions; the two existing runners own compute."""

    def __init__(self, output, plan):
        self.output = output
        self.plan = plan
        self.folder = output / "chain"
        self.status_path = self.folder / "status.json"
        self.state = read_json(self.status_path) if self.status_path.exists() else dict(
            schema=1, status="WAITING", active_stage=None,
            stages={stage: dict(attempt=1, status="WAITING") for stage in STAGES})

    def record(self, stage, status, *, observed=None, detail=None):
        state = self.state
        state.update(status=status, active_stage=stage, updated_at=utc())
        state.pop("detail", None)
        if detail is not None:
            state["detail"] = detail
        if stage is not None:
            item = state["stages"][stage]
            item["status"] = status
            if observed is not None:
                item["runner"] = brief(observed)
        atomically_write_json(self.status_path, state)

    def submit_when_available(self, stage, attempt):
        stop = self.folder / "stop.json"
        while not stop.exists():
            try:
                return submit(self.plan, self.folder, stage, attempt)
            except GPUOccupied as busy:
                self.record(stage, "WAITING_FOR_GPU", detail=str(busy))
                wake = time.monotonic() + gpu_retry_seconds()
                while not stop.exists() and time.monotonic() < wake:
                    time.sleep(min(POLL_SECONDS, max(0, wake - time.monotonic())))
        return None

    def wait(self, stage, attempt, status):
        last = None
        while status.get("status") in {"ACCEPTED", "RUNNING"} or (
                status.get("status") in TERMINAL and status.get("supervisor_alive") is True):
            phase = "STOP_REQUESTED" if (self.folder / "stop.json").exists() else status["status"]
            current = phase, brief(status)
            if current != last:
                self.record(stage, phase, observed=status)
                last = current
            time.sleep(POLL_SECONDS)
            status = inspect(self.output, stage, attempt)
            require(status is not None, "accepted runner request disappeared")
        return status

    def advance(self, resume):
        self.state.pop("controller_exit_code", None)
        stage = None
        observed = None
        try:
            validate_plan(self.plan, self.output)
            for stage in STAGES:
                observed = None
                item = self.state["stages"][stage]
                attempt = item["attempt"]
                observed = inspect(self.output, stage, attempt)
                was_complete = observed is not None and clean_terminal(observed) and observed["status"] == "SUCCEEDED"
                if (observed is not None and clean_terminal(observed) and observed["status"] != "SUCCEEDED"
                        and resume and not (self.folder / "stop.json").exists()):
                    attempt += 1
                    item.clear()
                    item["attempt"] = attempt
                    self.record(stage, "WAITING")
                    observed = inspect(self.output, stage, attempt)
                if observed is None:
                    if (self.folder / "stop.json").exists():
                        self.record(stage, "STOPPED_BEFORE_SUBMISSION")
                        return 130
                    self.record(stage, "WAITING")
                    observed = self.submit_when_available(stage, attempt)
                    if observed is None:
                        self.record(stage, "STOPPED_BEFORE_SUBMISSION")
                        return 130
                observed = self.wait(stage, attempt, observed)
                if not clean_terminal(observed):
                    self.record(stage, "HANDOFF_BLOCKED", observed=observed,
                                detail="runner terminal process group is unverified")
                    return 2
                if observed["status"] != "SUCCEEDED" or observed.get("exit_code") != 0:
                    self.record(stage, observed["status"] if observed["status"] != "SUCCEEDED" else "FAILED",
                                observed=observed)
                    return failure_code(observed)
                self.record(stage, "VERIFYING", observed=observed)
                if stage == "train":
                    verify_training(self.output, self.plan)
                else:
                    verify_evaluation(self.output, self.plan, observed["job_id"])
                self.record(stage, "SUCCEEDED", observed=observed)
                # Resume may only recuperate the first unfinished stage of this invocation.
                if not was_complete:
                    resume = False
            self.record(None, "SUCCEEDED")
            return 0
        except Exception as error:
            self.record(stage, "HANDOFF_BLOCKED", observed=observed, detail=repr(error))
            return 2


def status(output):
    folder = output / "chain"
    require((folder / "plan.json").is_file(), "formal chain has no persistent plan")
    view = read_json(folder / "status.json") if (folder / "status.json").exists() else {"status": "WAITING"}
    with (folder / "controller.lock").open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            view["controller_active"] = True
        else:
            view["controller_active"] = False
    view["stop_requested"] = (folder / "stop.json").exists()
    view["observed_runners"] = {}
    for stage, item in view.get("stages", {}).items():
        try:
            observed = inspect(output, stage, item["attempt"])
            if observed is not None:
                view["observed_runners"][stage] = brief(observed)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            view["observed_runners"][stage] = {"query_error": repr(error)}
    if not view["controller_active"] and view["status"] in {"ACCEPTED", "RUNNING", "VERIFYING", "STOP_REQUESTED", "WAITING_FOR_GPU"}:
        view["persisted_status"] = view["status"]
        view["status"] = "CONTROLLER_ABSENT"
    return view


def detach(output, plan, *, resume):
    folder = output / "chain"
    with (folder / "controller.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            plan_path = folder / "plan.json"
            require(not plan_path.exists() or read_json(plan_path) == plan, "existing chain plan differs")
            return status(output) if plan_path.exists() else {"status": "STARTING", "controller_active": True}
        plan_path = folder / "plan.json"
        if plan_path.exists():
            require(read_json(plan_path) == plan, "existing chain plan differs")
        else:
            require(not resume and all(p == folder for p in output.iterdir()), "formal output already has other work")
            atomically_write_json(plan_path, plan)
        if resume:
            with (folder / "transition.lock").open("a+") as transition:
                fcntl.flock(transition, fcntl.LOCK_EX)
                stop = folder / "stop.json"
                if stop.exists():
                    stamp = read_json(stop)["at"].replace(":", "-")
                    stop.rename(folder / f"stop-{stamp}.json")
                    fsync_dir(folder)
        args = [str(launch.PYTHON), "-B", "-m", PACKAGE, "_worker", "--output", str(output),
                "--controller-fd", str(lock.fileno()), "--plan-sha256", sha(plan_path)]
        if resume:
            args.append("--resume")
        with (folder / "controller.log").open("ab") as log:
            worker = subprocess.Popen(args, cwd=launch.ROOT, stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True, pass_fds=(lock.fileno(),))
    return dict(status(output), controller_pid=worker.pid)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="command", required=True)
    for command in ("start", "query", "resume", "stop", "_worker"):
        cli.add_parser(command).add_argument("--output", type=Path, required=True)
    for flag in ("--commit", "--gpu", "--formal-gate", "--formal-gate-sha256"):
        cli.choices["start"].add_argument(flag, required=True)
    child = cli.choices["_worker"]
    child.add_argument("--controller-fd", type=int, required=True)
    child.add_argument("--plan-sha256", required=True)
    child.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output
    launch.validate_output(output)
    folder = output / "chain"
    plan_path = folder / "plan.json"
    require(not folder.is_symlink(), "formal control folder must not be a symlink")
    if args.command == "start":
        plan = dict(schema=1, commit=args.commit, gpu=args.gpu, output=str(output),
                    formal_gate=args.formal_gate, formal_gate_sha256=args.formal_gate_sha256,
                    source_manifest_sha256=sha(launch.ROOT / "SOURCE.sha256"))
        validate_plan(plan, output)
        output.mkdir(exist_ok=True)
        folder.mkdir(exist_ok=True)
        result = detach(output, plan, resume=False)
    elif args.command == "_worker":
        fd = args.controller_fd
        fdstat, lockstat = os.fstat(fd), (folder / "controller.lock").stat()
        require((fdstat.st_dev, fdstat.st_ino) == (lockstat.st_dev, lockstat.st_ino), "invalid inherited controller lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(sha(plan_path) == args.plan_sha256, "persistent chain plan drift")
        os.set_inheritable(fd, False)
        controller = Chain(output, read_json(plan_path))
        code = controller.advance(args.resume)
        controller.state["controller_exit_code"] = code
        atomically_write_json(controller.status_path, controller.state)
        return code
    elif args.command == "resume":
        plan = read_json(plan_path)
        validate_plan(plan, output)
        result = detach(output, plan, resume=True)
    elif args.command == "stop":
        require(plan_path.is_file(), "formal chain has no persistent plan")
        with (folder / "transition.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            stop = folder / "stop.json"
            if not stop.exists():
                atomically_write_json(stop, dict(at=utc(), reason="operator stopped future submissions"))
        result = status(output)
    else:
        result = status(output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
