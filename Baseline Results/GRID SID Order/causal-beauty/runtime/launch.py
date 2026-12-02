"""Run one detached GRID encoder experiment using the existing project GPU lock."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run import write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--dataset", choices=("beauty", "instruments"), required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--checked-preflight", type=Path)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    job = args.job.resolve()
    project = args.project.resolve()
    status = dict(time=time.time(), gpu=args.gpu, dataset=args.dataset, preflight=args.preflight)
    if not args.worker:
        job.mkdir(parents=True)
        with (job / "supervisor.log").open("w") as log:
            proc = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--worker"],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True,
            )
        print(json.dumps(dict(status, job=str(job), submitted_pid=proc.pid)), flush=True)
        return

    status.update(pid=os.getpid(), session_id=os.getsid(0))
    status_path = job / "status.json"
    try:
        lock_path = project / "stage_gpu_locks" / f"gpu_{args.gpu}.lock"
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gpu_info = subprocess.check_output(
                ["nvidia-smi", f"--id={args.gpu}", "--query-gpu=uuid,name,memory.used",
                 "--format=csv,noheader,nounits"], text=True,
            ).strip()
            assert int(gpu_info.rsplit(",", 1)[1]) < 512, gpu_info
            gpu_uuid = gpu_info.split(",", 1)[0]
            argv = [sys.executable, "-u", str(Path(__file__).with_name("run.py")),
                    "--project", str(project), "--gpu", gpu_uuid, "--output", str(job / "run"),
                    "--dataset", args.dataset]
            if args.preflight:
                argv.append("--preflight")
            else:
                assert args.checked_preflight
                argv.extend(("--checked-preflight", str(args.checked_preflight.resolve())))
            with (job / "run.log").open("w") as log:
                child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, close_fds=True)
                status.update(state="running", worker_pid=child.pid, argv=argv, gpu_info=gpu_info)
                write(status_path, status)
                code = child.wait()
            status.update(state="failed" if code else "completed", exit_code=code, ended_at=time.time())
            write(status_path, status)
    except Exception as exc:
        status.update(state="failed", error=str(exc), ended_at=time.time())
        write(status_path, status)
        raise


if __name__ == "__main__":
    main()
