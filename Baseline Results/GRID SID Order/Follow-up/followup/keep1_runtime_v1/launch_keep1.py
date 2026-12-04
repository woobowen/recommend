"""Submit a test-only GRID job under the existing server GPU lock."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from eval_keep1 import read, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--formal-job", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--checked-smoke", type=Path)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    job = args.job.resolve()
    status = dict(run_key=args.formal_job.resolve().parent.name, gpu=args.gpu, smoke=args.smoke, time=time.time())
    if not args.worker:
        job.mkdir(parents=True, exist_ok=False)
        with (job / "supervisor.log").open("w") as log:
            proc = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--worker"],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        print(json.dumps(dict(status, job=str(job), submitted_pid=proc.pid)), flush=True)
        return

    status.update(pid=os.getpid(), session_id=os.getsid(0), cwd=str(Path.cwd()))
    try:
        if args.checked_smoke:
            smoke = read(args.checked_smoke / "run/stage_result.json")
            assert smoke["completed"] and smoke["smoke"] and smoke["run_key"] == status["run_key"]
            assert smoke["original_stage"] == str(args.formal_job.resolve() / "run/stage_result.json")
            assert read(args.checked_smoke / "status.json")["exit_code"] == 0
            hashes = read(args.checked_smoke / "run/source_manifest.json")["evaluation_files"]
            assert all(sha(Path(__file__).with_name(name)) == digest for name, digest in hashes.items())
            status["checked_smoke"] = str(args.checked_smoke.resolve())
        with (args.project / "stage_gpu_locks" / f"gpu_{args.gpu}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = subprocess.check_output(
                ["nvidia-smi", f"--id={args.gpu}", "--query-gpu=uuid,name,memory.used",
                 "--format=csv,noheader,nounits"], text=True,
            ).strip()
            if int(device.rsplit(",", 1)[1]) >= 512:
                raise RuntimeError("GPU is occupied: " + device)
            argv = [sys.executable, "-u", str(Path(__file__).with_name("eval_keep1.py")),
                    "--project", str(args.project.resolve()), "--formal-job", str(args.formal_job.resolve()),
                    "--output", str(job / "run"), "--gpu", device.split(",", 1)[0]]
            if args.smoke:
                argv.append("--smoke")
            with (job / "run.log").open("w") as log:
                child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                status.update(state="running", worker_pid=child.pid, argv=argv, gpu_info=device)
                write(job / "status.json", status)
                code = child.wait()
        status.update(state="completed" if code == 0 else "failed", exit_code=code, ended_at=time.time())
        write(job / "status.json", status)
        sys.exit(code)
    except Exception as exc:
        status.update(state="failed", error=str(exc), ended_at=time.time())
        write(job / "status.json", status)
        raise


if __name__ == "__main__":
    main()
