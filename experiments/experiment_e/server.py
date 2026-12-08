"""Deploy a fixed E Git tree and submit/query it with the existing new-server runner."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import tarfile
import tempfile
from pathlib import Path

BRANCH_PATH = "experiments/experiment_e"
ROOT = Path("/data/bwwu/experiment-e-prep")
RUNNER = "/home/bwwu/grid-audits/sid-extensions-p0/scripts/runner-398768a732bbfebd.py"
JOB_ROOT = "/home/bwwu/grid-audits/sid-extensions-p0/jobs"
NAMESPACE = "sid-extensions-p0/new-server"
DEPLOYMENT_SHA = "e610be95a47894472c3f6b8396af8eb48fb1a998696a3a4914af2d886cc00877"
RUNNER_SHA = "398768a732bbfebde4308486a0cedd924595157fda6cbff6a88f0bfaa512beff"
EXTENDED_RUNNER = str(Path(RUNNER).with_name("runner-a0-96h-79bc2e6c86d4410c.py"))
EXTENDED_RUNNER_SHA = "79bc2e6c86d4410caf91b92aec623dee369992d029a39cfd9693c6e16217b3e7"
SCP_STAGE = Path("/mnt/c/Users/lenovo/AppData/Local/Temp")
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=12"]


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def ssh(args):
    return subprocess.check_output(["ssh.exe", *SSH_OPTS, "new-server", shlex.join(map(str, args))],
                                   text=True)


def scp(path, destination):
    windows_path = subprocess.check_output(["wslpath", "-w", str(path)], text=True).strip()
    subprocess.run(["scp.exe", *SSH_OPTS, windows_path, f"new-server:{destination}"], check=True)


def repo(*args):
    worktree = Path(__file__).resolve().parents[2]
    return subprocess.check_output(["git", "-C", str(worktree), *args])


def stage_directory():
    parent = Path(os.environ.get("E_SCP_STAGE", SCP_STAGE))
    return tempfile.TemporaryDirectory(dir=parent, prefix="experiment-e-")


def deploy(commit, output):
    release = ROOT / "releases" / commit
    with stage_directory() as temporary:
        transfer = Path(temporary) / "experiment-e.tar"
        transfer.write_bytes(repo("archive", commit, BRANCH_PATH))
        entries = []
        with tarfile.open(transfer) as tar:
            for member in tar.getmembers():
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f"unexpected source member {member.name}")
                entries.append((member.name, hashlib.sha256(tar.extractfile(member).read()).hexdigest()))
        manifest = Path(temporary) / "SOURCE.sha256"
        manifest.write_text("".join(f"{digest}  {name}\n" for name, digest in entries))
        ssh(["mkdir", "-p", release.parent, ROOT / "requests"])
        nonce = release.parent / f".{commit}-{Path(temporary).name}"
        ssh(["mkdir", "-m", "700", nonce])
        scp(transfer, nonce / "experiment-e.tar")
        scp(manifest, nonce / "SOURCE.sha256")
        cmd = (
            "set -euo pipefail\n"
            'cd "$1"\n'
            'tar -xf experiment-e.tar\n'
            'sha256sum -c SOURCE.sha256\n'
            'test -z "$(find experiments -type l -print -quit)"\n'
            'ln -sT "$1" "$2"\n'
        )
        remote_output = ssh(["bash", "-c", cmd, "deploy-e", nonce, release])
        if len(remote_output.splitlines()) != len(entries):
            raise RuntimeError("server source check did not list all files")
        payload = {"commit": commit, "server_release": str(release), "transport": "Windows OpenSSH/SCP",
                   "archive_sha256": sha(transfer), "sources": dict(entries), "readback": remote_output}
        output.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps({"release": str(release), "verified_files": len(entries)}))


def submit(args):
    root = ROOT / "releases" / args.commit / BRANCH_PATH
    joint = args.command == "submit-joint"
    if args.mode.startswith("formal") and not joint:
        raise ValueError("formal E submission uses submit-joint")
    route = "llama" if joint else args.route
    route_cfg = Path(__file__).with_name(route + ".json")
    cfg_source = json.loads(repo("show", f"{args.commit}:{BRANCH_PATH}/{route_cfg.name}"))
    assets = json.loads(repo("show", f"{args.commit}:{BRANCH_PATH}/{cfg_source['asset_file']}"))
    if joint:
        schedules = json.loads(repo("show", f"{args.commit}:{BRANCH_PATH}/joint_schedule.json"))
        timeout = schedules[args.mode]["runner_timeout_seconds"]
    else:
        budget = cfg_source[args.mode.split("-")[0]]
        timeout = (budget.get("evaluation_timeout_seconds", budget["timeout_seconds"])
                   if args.mode.endswith("-eval") else budget["timeout_seconds"])
    runner, runner_sha = ((EXTENDED_RUNNER, EXTENDED_RUNNER_SHA) if timeout > 86400
                          else (RUNNER, RUNNER_SHA))
    recorded_runner = ssh(["sha256sum", runner, runner + ".deployment.json"]).splitlines()
    if [line.split()[0] for line in recorded_runner] != [runner_sha, DEPLOYMENT_SHA]:
        raise RuntimeError("remote runner identity differs")
    listing = ssh(["bash", "-c", 'set -e; cd "$1"; sha256sum --quiet -c SOURCE.sha256; cat SOURCE.sha256',
                   "e-job-inputs", ROOT / "releases" / args.commit])
    inputs = []
    for line in listing.splitlines():
        digest, relative = line.split("  ", 1)
        expected = hashlib.sha256(repo("show", f"{args.commit}:{relative}")).hexdigest()
        if digest != expected:
            raise RuntimeError(f"server manifest versus Git differs: {relative}")
        inputs.append({"path": str(ROOT / "releases" / args.commit / relative), "sha256": digest})
    if joint:
        argv = ["/usr/bin/python3", "-B", str(root / "joint_job.py"), "--mode", args.mode,
                "--grid-gpu", args.grid_gpu, "--llama-gpu", args.llama_gpu]
    else:
        argv = [assets["python"], "-B", str(root / "run_job.py"), "--config", str(root / route_cfg.name),
                "--mode", args.mode, "--gpu", args.gpu, "--replicas", str(args.replicas)]
        if args.paired_grid:
            argv.append("--paired-grid")
    if args.mode.startswith("formal"):
        if not args.authorize_formal:
            raise ValueError("formal job requires explicit authorization")
        argv.append("--authorize-formal")
    for key in ("checkpoint", "resume"):
        value = getattr(args, key, None)
        if value:
            if not value.startswith(JOB_ROOT + "/") or not value.endswith(".pt"):
                raise ValueError("checkpoint must be in an existing runner job output")
            digest = ssh(["sha256sum", value]).split()[0]
            inputs.append({"path": value, "sha256": digest})
            argv.extend(("--" + key, value))
    environment = {"CUDA_VISIBLE_DEVICES": args.llama_gpu if joint else args.gpu,
                   "PYTHONDONTWRITEBYTECODE": "1",
                   "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2",
                   "MKL_NUM_THREADS": "2"}
    if route == "llama":
        cuda_home = "/data/bwwu/lc-rec/offload-20261108/cuda-12.4"
        torch_lib = "/data/bwwu/envs/grid-20261009-e61baf3/lib/python3.10/site-packages/torch/lib"
        environment.update(CUDA_HOME=cuda_home, LD_LIBRARY_PATH=f"{cuda_home}/lib64:{torch_lib}",
                           DS_ACCELERATOR="cuda", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    else:
        environment.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", TF_CPP_MIN_LOG_LEVEL="2")
    request = {
        "schema": 1, "host": "zwlab-01", "uid": 1005, "user": "bwwu",
        "namespace": NAMESPACE, "deployment_sha256": DEPLOYMENT_SHA,
        "capture_version": args.commit, "job_id": args.job, "argv": argv, "cwd": str(root),
        "inputs": inputs, "env": environment,
        "timeout_seconds": timeout,
    }
    request_path = ROOT / "requests" / (args.job + ".json")
    with stage_directory() as temporary:
        local = Path(temporary) / "request.json"
        local.write_text(json.dumps(request, indent=2) + "\n")
        scp(local, str(request_path) + "." + Path(temporary).name)
        receipt = ssh(["/usr/bin/python3", "-I", "-S", "-B", runner, "submit", JOB_ROOT,
                       str(request_path) + "." + Path(temporary).name])
    print(receipt, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    deployment = commands.add_parser("deploy")
    deployment.add_argument("commit")
    deployment.add_argument("output", type=Path)
    launch = commands.add_parser("submit")
    launch.add_argument("commit")
    launch.add_argument("job")
    launch.add_argument("route", choices=("grid", "llama"))
    launch.add_argument("mode", choices=("probe", "probe-eval", "capacity", "formal", "formal-eval"))
    launch.add_argument("gpu")
    launch.add_argument("--replicas", type=int, choices=(1, 2), default=1)
    launch.add_argument("--paired-grid", action="store_true")
    launch.add_argument("--checkpoint")
    launch.add_argument("--resume")
    launch.add_argument("--authorize-formal", action="store_true")
    joint = commands.add_parser("submit-joint")
    joint.add_argument("commit")
    joint.add_argument("job")
    joint.add_argument("mode", choices=("joint-check", "dual-check", "formal"))
    joint.add_argument("grid_gpu")
    joint.add_argument("llama_gpu")
    joint.add_argument("--authorize-formal", action="store_true")
    query = commands.add_parser("query")
    query.add_argument("job")
    args = parser.parse_args()
    if args.command == "deploy":
        deploy(args.commit, args.output)
    elif args.command in {"submit", "submit-joint"}:
        submit(args)
    else:
        print(ssh(["/usr/bin/python3", "-I", "-S", "-B", RUNNER, "query", Path(JOB_ROOT) / args.job]),
              end="")


if __name__ == "__main__":
    main()
