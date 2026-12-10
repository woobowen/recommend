"""Replay the last historical IPA evaluation with task-local process tracing."""

import argparse
from contextlib import nullcontext
import fcntl
import functools
import json
import os
from pathlib import Path
import runpy
import sys
import time
import traceback


UNIT = "llama-letter-instruments-a0-42"
HISTORICAL_JOB = "ipa-eight-llama-20261209-r0"
HISTORICAL_COMMIT = "bec2ccaab7f4a50793f9f22d7978513fd2dcabae"
CHECKPOINT = (Path("/data/bwwu/ipa-eight-20261209/runs") /
              HISTORICAL_JOB / UNIT / "QLU" / "step-2.pt")
MODULE = "experiments.ipa_eight.probe"


def evaluator(args, directory):
    from multiprocessing import util

    from experiments.ipa_eight.queue import append

    log = directory / "process-creation.jsonl"

    def audit(event, arguments):
        if event in {"subprocess.Popen", "os.fork", "os.posix_spawn"}:
            append(log, {"event": event, "pid": os.getpid(), "ppid": os.getppid(),
                         "executable": str(arguments[0]) if arguments else None,
                         "stack": traceback.format_list(traceback.extract_stack(limit=14)[:-1])})

    original = util.spawnv_passfds

    @functools.wraps(original)
    def spawn(path, arguments, fds):
        stack = traceback.format_list(traceback.extract_stack(limit=14)[:-1])
        child = original(path, arguments, fds)
        append(log, {"event": "multiprocessing.util.spawnv_passfds",
                     "pid": os.getpid(), "ppid": os.getppid(), "child_pid": child,
                     "argv": [os.fsdecode(value) for value in arguments], "stack": stack})
        return child

    util.spawnv_passfds = spawn
    sys.addaudithook(audit)
    job = "intentional-provenance-mismatch" if args.fail_child else HISTORICAL_JOB
    sys.argv = [MODULE, "evaluate", "--unit", UNIT, "--method", "QLU",
                "--job", job, "--commit", HISTORICAL_COMMIT, "--output", str(directory)]
    lifetime = nullcontext()
    if args.shutdown_helper:
        lifetime = runpy.run_path(str(args.shutdown_helper))["close_compile_workers"]()
    with lifetime:
        runpy.run_module(MODULE, run_name="__main__", alter_sys=True)


def run(args, output):
    from experiments.ipa_eight.config import units
    from experiments.ipa_eight.queue import LOCKS, append, run as run_stage, worker_env
    from experiments.experiment_e.run_job import snapshot

    directory = output / "QLU"
    directory.mkdir()
    (directory / "step-2.pt").symlink_to(CHECKPOINT.resolve(strict=True))
    events = output / "queue.jsonl"
    argv = [units()[UNIT]["assets"]["python"], "-B", str(Path(__file__).resolve()),
            "--gpu", args.gpu, "--evaluator"]
    if args.shutdown_helper:
        argv.extend(("--shutdown-helper", str(args.shutdown_helper)))
    if args.fail_child:
        argv.append("--fail-child")
    env = worker_env("llama", args.gpu)
    if not args.fail_child:
        with (LOCKS / f"{args.gpu}.lock").open("a") as lease:
            append(events, {"event": "waiting_for_gpu_lease"})
            deadline = time.monotonic() + 180
            while True:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.25)
            occupancy = snapshot(args.gpu)
            devices = [d for d in occupancy["devices"] if d["uuid"] == args.gpu]
            if (len(devices) != 1 or int(devices[0]["memory.free"]) < 23000
                    or any(p["gpu_uuid"] == args.gpu for p in occupancy["apps"])):
                raise RuntimeError("historical single evaluation requires a free target GPU")
            append(events, {"event": "gpu_lease_acquired", "snapshot": occupancy})
            return run_stage(argv, env, output / "evaluate.log", args.gpu, events,
                             f"{UNIT}/QLU/evaluate")
    # This deliberately fails before model creation. It is an actual evaluator
    # failure, using the same launch/wait path, and needs no card reservation.
    env["CUDA_VISIBLE_DEVICES"] = ""
    return run_stage(argv, env, output / "evaluate.log", args.gpu, events,
                     f"{UNIT}/QLU/evaluate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--evaluator", action="store_true")
    parser.add_argument("--fail-child", action="store_true")
    parser.add_argument("--shutdown-helper", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    output = Path(os.environ["GRID_JOB_DIR"]) / "output"
    if args.evaluator:
        evaluator(args, output / "QLU")
    else:
        sys.exit(run(args, output))


if __name__ == "__main__":
    main()
