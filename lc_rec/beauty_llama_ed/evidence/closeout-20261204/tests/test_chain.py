"""CPU-only integration fixture for the server controller and pinned Beauty runner."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import pwd
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

from lc_rec.beauty_history_attention.formal import RUNNER_SHA
from lc_rec.beauty_history_attention.identity import require, sha
from lc_rec.beauty_history_attention.prediction_store import atomically_write_json, read_json
from lc_rec.beauty_llama_ed import chain

PACKAGE = "lc_rec.beauty_llama_ed.evidence.closeout-20261204.tests.test_chain"
FIXTURE_REPO = Path(__file__).resolve().parents[5]
RUNTIME_REPO = Path(os.environ.get("ED_CHAIN_FIXTURE_RUNTIME_ROOT", str(FIXTURE_REPO)))
COMMIT = "f" * 40


def execute_worker(output, stage, attempt, scenario):
    # Deliberately tiny files have no model state or real data.
    time.sleep(1.5 if scenario in {"controller-loss", "stop-after-train"} else 0.5)
    if stage == "train":
        out = output / "training"
        out.mkdir(exist_ok=True)
        if scenario == "timeout" and attempt == 1:
            (out / "latest.fixture").write_text("isolated-finished-checkpoint")
            time.sleep(15)
        if scenario == "fail-once" and attempt == 1:
            return 143
        if scenario != "missing-selection":
            atomically_write_json(out / "complete.json", {"isolated_fixture": True, "attempt": attempt})
    else:
        for member in ("generation/final", "metrics", "comparison"):
            path = output / member
            path.mkdir(parents=True)
            atomically_write_json(path / "completion.json", {"isolated_fixture": True})
        atomically_write_json(output / "complete.json", dict(
            status="COMPLETE", source_commit=COMMIT, job_id=os.environ["GRID_JOB_ID"],
            train=sha(output / "training/complete.json"), generation=sha(output / "generation/final/completion.json"),
            metrics=sha(output / "metrics/completion.json"),
            comparison=sha(output / "comparison/completion.json")))
    print(json.dumps({"stage": stage, "attempt": attempt, "scenario": scenario, "gpu_used": False}), flush=True)
    return 0


def configure(root):
    """Apply only in the isolated test executable and never produce approval records."""
    require(root.name == COMMIT and root.parent.parent == Path(tempfile.gettempdir()).resolve()
            and root.parent.name.startswith("ed-chain-fixture-") and root.resolve() == root,
            "fixture must use its isolated temporary directory")
    fixture = read_json(root / "fixture.json")
    jobs = root / "jobs"
    runner_path = root / "isolated_beauty_runner.py"
    deployment_path = runner_path.with_suffix(".py.deployment.json")
    deployment = read_json(deployment_path)
    require(sha(runner_path) == RUNNER_SHA and deployment["job_root"] == str(jobs), "fixture runner identity")

    def fixture_runner(action, *args):
        command = [sys.executable, "-I", "-S", "-B", str(runner_path), action, *map(str, args)]
        result = json.loads(subprocess.check_output(command, text=True))
        if action == "submit" and fixture["lost_response"] and "formal-train-r1" in str(args[-1]):
            raise subprocess.CalledProcessError(17, command, output="deliberately dropped after runner accepted")
        if (action == "query" and fixture["scenario"] == "uncertain-cleanup"
                and result["status"] == "SUCCEEDED"):
            result["cleanup_verified"] = False
        return result

    def fixture_request(args):
        require(args.output.parent == root and args.scope == "formal", "outside test output")
        # This is an ordinary runner schema with only CPU fixture commands.
        return {**{key: deployment[key] for key in ("hostname", "uid", "user", "namespace") if key != "hostname"},
                "host": deployment["hostname"], "schema": 1, "deployment_sha256": sha(deployment_path),
                "job_id": chain.job_id(args.output, args.stage, args.attempt), "capture_version": COMMIT,
                "inputs": [], "cwd": str(root), "env": {"CUDA_VISIBLE_DEVICES": ""},
                "timeout_seconds": 1 if fixture["scenario"] == "timeout" and args.attempt == 1 else 30,
                "argv": [sys.executable, "-B", "-m", PACKAGE, "--isolated-worker", str(args.output),
                         args.stage, str(args.attempt), fixture["scenario"]]}

    def verify_fixture_selection(output, plan):
        receipt = read_json(output / "training/complete.json")
        require(plan["output"] == str(output) and receipt["isolated_fixture"] is True, "fixture selection drift")

    def fixture_path(output):
        require(output == root / "formal-test" and output.resolve() == output, "fixture output mismatch")

    def fixture_resources(_uuid):
        occupied = fixture["scenario"] == "busy-evaluation" and (root / "formal-test/training/complete.json").exists()
        occupied = occupied and not (root / "released-gpu.fixture").exists()
        return {"gpu": [0, "FIXTURE", "CPU-only test", 0, 999 if occupied else 0],
                "compute": ["fixture occupied"] if occupied else []}

    chain.BEAUTY_ROOT = root
    chain.GPU_IDS = {"FIXTURE": 0}
    chain.launch.ROOT = root
    chain.launch.PYTHON = Path(sys.executable)
    chain.launch.RUNNER = runner_path
    chain.launch.RUNNER_JOBS = jobs
    chain.launch.validate_output = fixture_path
    chain.launch.request = fixture_request
    chain.runner = fixture_runner
    chain.resources = fixture_resources
    chain.verify_training = verify_fixture_selection
    chain.validate_plan = lambda plan, output: require(plan["output"] == str(output), "fixture plan drift")
    chain.PACKAGE = PACKAGE
    chain.POLL_SECONDS = 0.1
    chain.gpu_retry_seconds = lambda: 0.5


def run_controller(root, command):
    args = [command, "--output", str(root / "formal-test")]
    if command == "start":
        args.extend(["--commit", COMMIT, "--gpu", "FIXTURE", "--formal-gate", "unissued-fixture-gate",
                     "--formal-gate-sha256", "absent-fixture-record"])
    proc = subprocess.run([sys.executable, "-B", "-m", PACKAGE, "--isolated-controller", *args], cwd=root,
                          env=os.environ | {"PYTHONPATH": os.pathsep.join(map(str, (RUNTIME_REPO, FIXTURE_REPO)))},
                          text=True, capture_output=True, check=True)
    return json.loads(proc.stdout)


def wait_for(root, predicate):
    last = None
    for _ in range(170):
        last = run_controller(root, "query")
        if predicate(last):
            return last
        time.sleep(0.1)
    raise AssertionError(f"fixture did not reach required state: {last}")


def job_listing(root):
    return sorted(p.name.rsplit("-", 2)[1] + "-" + p.name.rsplit("-", 1)[1]
                  for p in (root / "jobs").glob("*") if (p / "accepted.json").exists())


def record_runner(root):
    result = {}
    for job in sorted((root / "jobs").glob("*")):
        result[job.name] = {file.name: read_json(file) for file in job.glob("*.json")}
        if (job / "work.log").is_file():
            result[job.name]["work.log"] = (job / "work.log").read_text()
    return result


def fixture_run(scenario, evidence):
    with tempfile.TemporaryDirectory(prefix="ed-chain-fixture-") as workspace:
        root = Path(workspace) / COMMIT
        root.mkdir()
        exe = root / "isolated_beauty_runner.py"
        shutil.copyfile(RUNTIME_REPO / "lc_rec/shuffle_v2/beauty_runner.py", exe)
        require(sha(exe) == RUNNER_SHA, "fixture must execute the pinned Beauty runner bytes")
        atomically_write_json(exe.with_suffix(".py.deployment.json"), dict(job_root=str(root / "jobs"),
                              hostname=socket.gethostname(), uid=os.getuid(), user=pwd.getpwuid(os.getuid()).pw_name,
                              namespace="ISOLATED_ED_CHAIN_FIXTURE"))
        (root / "SOURCE.sha256").write_text("fixture does not represent a production deployment\n")
        atomically_write_json(root / "fixture.json", dict(scenario=scenario, lost_response=(scenario == "loss-and-duplicate")))
        start = run_controller(root, "start")
        result = {"first_client_exited": True, "start": start}
        if scenario == "loss-and-duplicate":
            duplicate = run_controller(root, "start")
            require(duplicate["controller_active"] and "controller_pid" not in duplicate, "duplicate controller")
            result["duplicate_start"] = duplicate
        if scenario == "controller-loss":
            before = wait_for(root, lambda state: state["status"] == "RUNNING" and state["active_stage"] == "train")
            controller = start["controller_pid"]
            pidfd = os.pidfd_open(controller)
            try:
                argv = Path(f"/proc/{controller}/cmdline").read_bytes().split(b"\x00")
                require(PACKAGE.encode() in argv and str(root / "formal-test").encode() in argv
                        and os.getsid(controller) == controller, "fixture controller identity or detachment")
                signal.pidfd_send_signal(pidfd, signal.SIGKILL)
            finally:
                os.close(pidfd)
            lost = wait_for(root, lambda state: state["status"] == "CONTROLLER_ABSENT")
            require(lost["observed_runners"]["train"]["request_sha256"] == before["observed_runners"]["train"]["request_sha256"],
                    "controller loss changed the active runner identity")
            result.update(controller_before_loss=before, controller_loss=lost, resume=run_controller(root, "resume"))
        if scenario == "stop-after-train":
            wait_for(root, lambda state: state["status"] == "RUNNING" and state["active_stage"] == "train")
            result["stop"] = run_controller(root, "stop")
        if scenario == "busy-evaluation":
            waiting = wait_for(root, lambda state: state["status"] == "WAITING_FOR_GPU")
            require(waiting["controller_active"] and job_listing(root) == ["train-r1"], "occupied GPU advanced to evaluation")
            result["resource_wait"] = waiting
            with (root / "gpu-0.lock").open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                (root / "released-gpu.fixture").touch()
                waiting = wait_for(root, lambda state: state["status"] == "WAITING_FOR_GPU"
                                   and state.get("detail") == "shared Beauty GPU lock is occupied")
                require(job_listing(root) == ["train-r1"], "occupied shared lock advanced to evaluation")
                result["shared_lock_wait"] = waiting
        done = wait_for(root, lambda state: not state["controller_active"] and "controller_exit_code" in state)
        result["first_final"] = done
        observed = job_listing(root)
        if scenario in {"loss-and-duplicate", "busy-evaluation", "controller-loss"}:
            require(done["status"] == "SUCCEEDED" and observed == ["evaluation-r1", "train-r1"], "automatic continuation failed")
        elif scenario == "fail-once":
            require(done["status"] == "FAILED" and done["controller_exit_code"] == 143 and observed == ["train-r1"],
                    "training failure allowed evaluation or lost the child exit code")
            result["resume"] = run_controller(root, "resume")
            done = wait_for(root, lambda state: not state["controller_active"])
            require(done["status"] == "SUCCEEDED" and job_listing(root) == ["evaluation-r1", "train-r1", "train-r2"],
                    "retry did not keep prior attempt and submit exactly one evaluation")
        elif scenario == "timeout":
            require(done["status"] == "TIMED_OUT" and done["controller_exit_code"] == 124 and observed == ["train-r1"]
                    and (root / "formal-test/training/latest.fixture").read_text() == "isolated-finished-checkpoint"
                    and done["observed_runners"]["train"]["cleanup_verified"], "timeout or checkpoint protection failed")
        elif scenario == "stop-after-train":
            require(done["status"] == "STOPPED_BEFORE_SUBMISSION" and done["controller_exit_code"] == 130
                    and observed == ["train-r1"], "stop did not prevent stage handoff")
        else:
            require(done["status"] == "HANDOFF_BLOCKED" and observed == ["train-r1"],
                    "training with missing output or unverified cleanup allowed evaluation")
        result.update(final=done, accepted_jobs=job_listing(root), runners=record_runner(root), gpu_used=False)
        if evidence:
            atomically_write_json(evidence / (scenario + ".json"), result)
        print(json.dumps({"scenario": scenario, "status": done["status"], "accepted_jobs": result["accepted_jobs"],
                          "controller_exit_code": done["controller_exit_code"], "gpu_used": False}), flush=True)


def main():
    if sys.argv[1:2] == ["--isolated-controller"] or "--controller-fd" in sys.argv:
        configure(Path.cwd())
        if sys.argv[1:2] == ["--isolated-controller"]:
            del sys.argv[1]
        return chain.main()
    if sys.argv[1:2] == ["--isolated-worker"]:
        output, stage, attempt, scenario = sys.argv[2:]
        configure(Path(output).parent)
        chain.launch.validate_output(Path(output))
        return execute_worker(Path(output), stage, int(attempt), scenario)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.evidence:
        args.evidence.mkdir(parents=True, exist_ok=False)
    for scenario in ("loss-and-duplicate", "controller-loss", "fail-once", "missing-selection", "uncertain-cleanup",
                     "busy-evaluation", "timeout", "stop-after-train"):
        fixture_run(scenario, args.evidence)
    return 0


if __name__ == "__main__":
    sys.exit(main())
