"""Run one GRID job independently of SSH, using the existing GPU lock."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from prepare import read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--dataset", choices=("instruments", "toys"), required=True)
    parser.add_argument("--architecture", choices=("causal", "decoder"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--job", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--checked-preflight", type=Path)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    job, project = args.job.resolve(), args.project.resolve()
    status = dict(time=time.time(), gpu=args.gpu, dataset=args.dataset,
                  architecture=args.architecture, seed=args.seed, preflight=args.preflight)
    if not args.worker:
        job.mkdir(parents=True)
        with (job / "supervisor.log").open("w") as log:
            child = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--worker"],
                cwd=project, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True,
            )
        print(json.dumps(dict(status, job=str(job), submitted_pid=child.pid)), flush=True)
        return

    status.update(pid=os.getpid(), session_id=os.getsid(0), cwd=str(project))
    output = job / "status.json"
    try:
        if args.checked_preflight:
            checked = args.checked_preflight.resolve()
            assert read(checked.parent / "status.json")["exit_code"] == 0
            status["checked_preflight"] = str(checked)
        with (project / "stage_gpu_locks" / f"gpu_{args.gpu}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gpu = subprocess.check_output(
                ["nvidia-smi", f"--id={args.gpu}", "--query-gpu=uuid,name,memory.used",
                 "--format=csv,noheader,nounits"], text=True,
            ).strip()
            assert int(gpu.rsplit(",", 1)[1]) < 512, gpu
            argv = [sys.executable, "-u", str(Path(__file__).with_name("train_eval.py")),
                    "--project", str(project), "--dataset", args.dataset,
                    "--architecture", args.architecture, "--seed", str(args.seed),
                    "--gpu", gpu.split(",", 1)[0], "--output", str(job / "run")]
            if args.preflight:
                argv.append("--preflight")
            else:
                argv.extend(("--checked-preflight", status["checked_preflight"]))
            with (job / "run.log").open("w") as log:
                child = subprocess.Popen(argv, cwd=project, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, close_fds=True)
                status.update(state="running", worker_pid=child.pid, argv=argv, gpu_info=gpu)
                write(output, status)
                code = child.wait()
            status.update(state="failed" if code else "completed", exit_code=code, ended_at=time.time())
            write(output, status)
    except Exception as exc:
        status.update(state="failed", error=str(exc), ended_at=time.time())
        write(output, status)
        raise
    sys.exit(code)


if __name__ == "__main__":
    main()
