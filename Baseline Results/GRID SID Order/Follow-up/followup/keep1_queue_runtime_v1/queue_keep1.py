"""Run the fixed-first evaluation after the original formal job exits successfully."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

from prepare import read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--formal-job", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    job = args.formal_job.resolve()
    queue = args.queue.resolve()
    if not args.worker:
        queue.mkdir(parents=True)
        with (queue / "supervisor.log").open("w") as log:
            proc = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--worker"],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True,
            )
        print(f"{queue} supervisor_pid={proc.pid}", flush=True)
        return

    status = {"dependency": str(job), "gpu": args.gpu, "started_at": time.time()}
    receipt = queue / "status.json"

    def report(state, **fields):
        status.update(state=state, time=time.time(), **fields)
        write(receipt, status)

    def wait_success(path, waiting_state, timeout):
        deadline = time.monotonic() + timeout
        report(waiting_state, watched=str(path))
        while time.monotonic() < deadline:
            record = path / "status.json"
            if record.exists():
                result = read(record)
                if result["state"] == "completed" and result["exit_code"] == 0:
                    return
                if result["state"] == "failed":
                    raise RuntimeError(f"Upstream job failed: {path}")
            time.sleep(10)
        raise TimeoutError(f"Timed out waiting for {path}")

    try:
        wait_success(job, "waiting_for_original_job", 24 * 60 * 60)
        argv = [sys.executable, "-u", str(Path(__file__).with_name("launch_keep1.py")),
                "--project", str(args.project.resolve()), "--formal-job", str(job),
                "--gpu", str(args.gpu)]
        smoke = job.with_name("keep1_smoke_v1")
        full = job.with_name("keep1_formal_v1")
        subprocess.run([*argv, "--job", str(smoke), "--smoke"], check=True)
        wait_success(smoke, "waiting_for_smoke", 15 * 60)
        subprocess.run([*argv, "--job", str(full), "--checked-smoke", str(smoke)], check=True)
        wait_success(full, "testing", 60 * 60)
        report("completed")
    except Exception as exc:
        report("failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
