"""Local process fixture for the formal handoff. No CUDA or live campaign access."""
import importlib.util
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from experiments.ipa_eight.formal_dispatch import atomic, proc_identity, read
from experiments.ipa_eight.formal_handoff import PU, check_original_members, drain, freeze

GRID = "grid-fixture"
TOKENS = {GRID: "1" * 32, PU: "2" * 32}


def fixture_worker(root, name):
    path = root / "jobs" / name / "attempt-001"
    if name == GRID:
        while not (path / "pause.request").exists():
            time.sleep(0.01)
        checkpoint = path / "last.pt"
        checkpoint.write_bytes(b"fixture checkpoint")
        atomic(path / "result.json", {"id": name, "status": "PAUSED", "step": 37,
                                      "checkpoint": str(checkpoint)})
        return
    checkpoint = path / "384.pt"
    checkpoint.write_bytes(b"fixture llama checkpoint")
    gate = {"job_id": PU, "config_sha256": "fixture", "token": "fresh", "phase": "validation",
            "step": 384, "condition": None}
    atomic(path / "pipeline.json", {"job_id": PU, "config_sha256": "fixture", "stages": {
        "train-000384": {"checkpoint": {"file": str(checkpoint), "bytes": checkpoint.stat().st_size}}
    }})
    atomic(path / "phase_admit.json", {"token": "previous"})
    atomic(path / "phase_request.json", gate)
    atomic(path / "status.json", {**gate, "status": "WAITING_PHASE"})
    while True:
        time.sleep(0.1)


def fixture_coordinator(root):
    workers = {}
    for name in TOKENS:
        path = root / "jobs" / name / "attempt-001"
        path.mkdir(parents=True)
        env = dict(os.environ, IPA_FORMAL_ATTEMPT=TOKENS[name])
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "worker", str(root), name],
                                   env=env)
        workers[name] = {"state": "ACTIVE", "attempts": [{
            "path": str(path), "token": TOKENS[name], "process": proc_identity(process.pid)
        }]}
    atomic(root / "queue.json", {"coordinator": proc_identity(os.getpid()), "jobs": workers})
    while True:
        time.sleep(0.1)


def check(root):
    runner_file = root / "runner.py"
    shutil.copyfile("tools/sid-extensions-prep/runner.py", runner_file)
    runner_file.with_suffix(".py.deployment.json").write_text(json.dumps({"job_root": str(root)}))
    spec = importlib.util.spec_from_file_location("fixture_runner", runner_file)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    job = {"job_id": "ipa-fixture-handoff"}
    env = dict(os.environ, GRID_JOB_ID=job["job_id"], GRID_JOB_DIR=str(root))
    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "coordinator", str(root)],
                               env=env, start_new_session=True)
    group = runner.workgroup(process, job, root)
    runtime = {"worker": runner.identity(process.pid), "status": "RUNNING"}
    try:
        deadline = time.monotonic() + 10
        while not (root / "jobs" / PU / "attempt-001" / "phase_request.json").is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("fixture coordinator did not initialize")
            time.sleep(0.05)
        log = root / "events.jsonl"
        frozen = freeze(root / "queue.json", runtime, log)
        assert frozen and proc_identity(process.pid)["state"] == "T"
        drained = drain(root, frozen, runtime, log, root / "pause-intent.json")
        assert drained[GRID]["resume_step"] == 37 and drained[GRID]["exit_code"] == 0
        assert drained[PU]["boundary"]["committed_stages"] == ["train-000384"]
        assert drained[PU]["boundary"]["gate"]["token"] != drained[PU]["boundary"]["previous_ack"]["token"]
        assert read(Path(drained[GRID]["path"]) / "result.json")["status"] == "PAUSED"
        check_original_members(runtime, drained)
        cleanup = runner.stop_worker(process, group, root, "INTERRUPTED")
        assert cleanup["verified"] and process.returncode in {-9, -15}
        targets = {row["member"]["pid"] for row in cleanup["events"]}
        assert targets == {process.pid, drained[PU]["boundary"]["live_idle_wrapper"]["pid"]}
        print(json.dumps({"scope": "local CPU process fixture", "drained": drained,
                          "cleanup": cleanup, "events": log.read_text()}, indent=2))
    finally:
        if process.poll() is None:
            runner.stop_worker(process, group, root, "FIXTURE_CLEANUP")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with tempfile.TemporaryDirectory(prefix="ipa-handoff-fixture-") as path:
            check(Path(path))
    elif sys.argv[1] == "coordinator":
        fixture_coordinator(Path(sys.argv[2]))
    else:
        fixture_worker(Path(sys.argv[2]), sys.argv[3])
