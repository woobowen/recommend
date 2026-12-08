"""Run bounded E jobs and sample the selected device while the worker is live."""

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def smi(kind, fields):
    query = f"--query-{kind}={','.join(fields)}"
    stdout = subprocess.check_output(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True, timeout=15)
    return [dict(zip(fields, (v.strip() for v in row))) for row in csv.reader(stdout.splitlines())]


def snapshot(device):
    fields = ["index", "uuid", "pci.bus_id", "name", "memory.total", "memory.used",
              "memory.free", "memory.reserved", "utilization.gpu",
              "utilization.memory", "temperature.gpu"]
    devices = smi("gpu", fields)
    expected = {device} if isinstance(device, str) else set(device)
    if not expected.issubset({gpu["uuid"] for gpu in devices}):
        raise RuntimeError(f"requested physical GPU {device} not visible to nvidia-smi")
    apps = smi("compute-apps", ["gpu_uuid", "pid", "used_memory"])
    load = Path("/proc/loadavg").read_text().strip()
    memory = {line.partition(":")[0]: line.partition(":")[2].strip()
              for line in Path("/proc/meminfo").read_text().splitlines()
              if line.startswith(("MemAvailable:", "SwapFree:"))}
    output = Path(os.environ["GRID_JOB_DIR"]) / "output"
    disk = os.statvfs(output)
    return {"unix": time.time(), "devices": devices, "apps": apps, "loadavg": load,
            "host_memory": memory, "output_disk_free_B": disk.f_bavail * disk.f_frsize,
            "output_disk_path": str(output)}


def monitor(processes, output, device):
    with output.open("a", encoding="utf-8") as stream:
        while True:
            active = [p.pid for p in processes if p.poll() is None]
            stream.write(json.dumps(dict(snapshot(device), worker_pids=active)) + "\n")
            stream.flush()
            if not active or any(p.returncode not in (None, 0) for p in processes):
                break
            time.sleep(1)
    failures = [p.returncode for p in processes if p.returncode]
    if failures:
        raise subprocess.CalledProcessError(failures[0], processes[0].args)


def command(entry, config, mode, output, extra, python=sys.executable):
    return [python, "-B", str(ROOT / entry), "--config", str(config),
            "--mode", mode, "--output", str(output), *extra]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--mode", choices=("probe", "probe-eval", "capacity", "formal", "formal-eval"), required=True)
    parser.add_argument("--replicas", type=int, choices=(1, 2), default=1)
    parser.add_argument("--paired-grid", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--authorize-formal", action="store_true")
    args = parser.parse_args()
    if args.mode.startswith("formal"):
        parser.error("formal launch uses the joint_job.py scheduler")
    if args.mode.endswith("-eval") and args.checkpoint is None:
        parser.error("evaluation requires a selected checkpoint")
    if args.replicas == 2 and (args.mode != "capacity" or args.config.name != "grid.json"):
        parser.error("two replicas are available for isolated GRID capacity probes only")
    if args.paired_grid and (args.mode != "capacity" or args.config.name != "llama.json" or args.replicas != 1):
        parser.error("paired GRID requires one bounded LLaMA capacity replica")
    if args.resume and args.mode != "formal":
        parser.error("resume only applies to the formal training entry")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        parser.error("CUDA visibility must contain exactly the requested physical UUID")
    out = Path(os.environ["GRID_JOB_DIR"]) / "output"
    extra = ["--authorize-formal"] if args.authorize_formal else []
    if args.resume:
        extra.extend(("--resume", str(args.resume)))
    lock_file = Path("/data/bwwu/experiment-e-prep") / (args.gpu + ".lock")
    with lock_file.open("a") as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial = snapshot(args.gpu)
        (out / "preflight_gpu.json").write_text(json.dumps(initial, indent=2) + "\n")
        if any(app["gpu_uuid"] == args.gpu for app in initial["apps"]):
            raise RuntimeError("selected GPU already hosts a compute process")
        if args.mode.endswith("-eval"):
            lines = [("evaluation", command("evaluate.py", args.config, args.mode.split("-")[0],
                      out / "evaluation", [*extra, "--checkpoint", str(args.checkpoint)]))]
        else:
            lines = [(f"train-{i}", command("train.py", args.config, args.mode,
                      out / f"train-{i}", extra)) for i in range(args.replicas)]
        pair_env = None
        if args.paired_grid:
            grid_config = args.config.with_name("grid.json")
            grid_assets = json.loads(args.config.with_name("grid_assets.json").read_text())
            pair_env = os.environ.copy()
            for name in ("CUDA_HOME", "LD_LIBRARY_PATH", "DS_ACCELERATOR"):
                pair_env.pop(name, None)
            pair_env.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", TF_CPP_MIN_LOG_LEVEL="2")
            lines.append(("train-grid", command("train.py", grid_config, "capacity", out / "train-grid",
                                                [], python=grid_assets["python"])))
        jobs = []
        if len(lines) == 2:
            (out / "capacity-sync").mkdir()
        for name, argv in lines:
            stdout = stack.enter_context((out / (name + ".log")).open("x"))
            child_env = dict(pair_env if name == "train-grid" else os.environ)
            if len(lines) == 2:
                child_env.update(E_CAPACITY_SYNC=str(out / "capacity-sync"), E_CAPACITY_REPLICA=name)
            jobs.append(subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stdout,
                                         stderr=subprocess.STDOUT, env=child_env))
        try:
            monitor(jobs, out / "gpu.jsonl", args.gpu)
            if args.mode == "probe":
                reload_stdout = stack.enter_context((out / "reload.log").open("x"))
                reload_argv = [sys.executable, "-B", str(ROOT / "reload_check.py"),
                               "--config", str(args.config), "--output", str(out / "reload"),
                               "--checkpoint", str(out / "train-0" / "last.pt")]
                jobs.append(subprocess.Popen(reload_argv, stdin=subprocess.DEVNULL,
                                             stdout=reload_stdout, stderr=subprocess.STDOUT))
                monitor(jobs[-1:], out / "gpu.jsonl", args.gpu)
                stdout = stack.enter_context((out / "evaluation.log").open("x"))
                argv = command("evaluate.py", args.config, "probe", out / "evaluation",
                               ["--checkpoint", str(out / "train-0" / "best.pt")])
                jobs.append(subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stdout,
                                             stderr=subprocess.STDOUT))
                monitor(jobs[-1:], out / "gpu.jsonl", args.gpu)
        finally:
            for process in jobs:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


if __name__ == "__main__":
    main()
