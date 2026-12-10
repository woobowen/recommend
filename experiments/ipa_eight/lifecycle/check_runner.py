"""Exercise process drain and failure propagation with isolated Linux fixtures."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import pwd
import shutil
import socket
import subprocess
import sys
import tempfile
import time


LEADER = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({sys.argv[1]})"])
time.sleep(0.5)
sys.exit(int(sys.argv[2]))
"""


def check(source, evidence):
    with tempfile.TemporaryDirectory(prefix="ipa-runner-check-") as name:
        root = Path(name)
        runner = root / "runner.py"
        shutil.copyfile(source, runner)
        namespace = "ipa-lifecycle-fixtures"
        deployment = {"hostname": socket.gethostname(), "uid": os.getuid(),
                      "user": pwd.getpwuid(os.getuid()).pw_name,
                      "job_root": str(root / "jobs"), "namespace": namespace}
        raw = json.dumps(deployment).encode()
        runner.with_suffix(".py.deployment.json").write_bytes(raw)
        with subprocess.Popen(["sleep", "30"], start_new_session=True) as outsider:
            try:
                for job, seconds, exit_code, expected in (
                    ("natural", "1.5", "0", "SUCCEEDED"),
                    ("fallback", "60", "0", "WORKERS_TERMINATED"),
                    ("failed", "60", "7", "FAILED"),
                ):
                    spec = {"schema": 1, "host": deployment["hostname"], "uid": deployment["uid"],
                            "user": deployment["user"], "namespace": namespace,
                            "deployment_sha256": hashlib.sha256(raw).hexdigest(),
                            "job_id": job, "capture_version": "synthetic-process-fixture",
                            "argv": [sys.executable, "-c", LEADER, seconds, exit_code],
                            "cwd": str(root), "inputs": [], "timeout_seconds": 12,
                            "env": {"GRID_RUNNER_TRACE_MEMBERS": "1"}}
                    path = root / f"{job}.json"
                    path.write_text(json.dumps(spec))
                    command = [sys.executable, "-I", "-S", "-B", str(runner)]
                    subprocess.run([*command, "submit", deployment["job_root"], str(path)],
                                   check=True, stdout=subprocess.DEVNULL, timeout=15)
                    task = root / "jobs" / job
                    deadline = time.monotonic() + 15
                    while time.monotonic() < deadline:
                        status = json.loads(subprocess.check_output([*command, "query", str(task)], timeout=4))
                        if status["status"] not in {"ACCEPTED", "RUNNING"}:
                            break
                        time.sleep(0.1)
                    assert outsider.poll() is None, "cleanup affected an unrelated process"
                    (evidence / f"fixture-{job}.status.json").write_text(json.dumps(status, indent=2) + "\n")
                    for filename in ("members.jsonl", "cleanup.json", "supervisor.log"):
                        origin = task / filename
                        if origin.exists():
                            shutil.copyfile(origin, evidence / f"fixture-{job}.{filename}")
                    assert status["status"] == expected, status
                    assert status["cleanup_verified"] and status["exit_code"] == int(exit_code), status
                    assert not status["workgroup_observation"]["zombies"], status
                    cleanup = status["cleanup"]
                    if job == "natural":
                        assert cleanup["initial_observation"]["owned_live"] and not cleanup["events"], cleanup
                    else:
                        assert any(e["outcome"] == "SENT" for e in cleanup["events"]), cleanup
                    print(job, expected, int(exit_code))
            finally:
                outsider.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    check(args.source, args.evidence)
