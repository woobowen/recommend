"""Deploy, submit and query the fixed single-GPU benchmark on new-server."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from experiments.experiment_e.server import (
    DEPLOYMENT_SHA, JOB_ROOT, NAMESPACE, RUNNER, repo, scp, ssh, stage_directory,
)

from .server import ROOT, deploy

RUNNER_SOURCE = "tools/sid-extensions-prep/runner.py"
PLAN = "experiments/ipa_eight/benchmark_plan.json"


def runner_for(commit):
    digest = hashlib.sha256(repo("show", f"{commit}:{RUNNER_SOURCE}")).hexdigest()
    runner = Path(RUNNER).with_name(f"runner-{digest[:16]}.py")
    lines = ssh(["sha256sum", runner, str(runner) + ".deployment.json"]).splitlines()
    if [line.split()[0] for line in lines] != [digest, DEPLOYMENT_SHA]:
        raise RuntimeError("versioned benchmark runner differs from Git or accepted deployment")
    return runner


def submit(args):
    runner = runner_for(args.commit)
    release = ROOT / "releases" / args.commit
    listing = ssh(["bash", "-c",
                   'set -e; cd "$1"; sha256sum --quiet -c SOURCE.sha256; cat SOURCE.sha256',
                   "benchmark-job-inputs", release])
    inputs = []
    for line in listing.splitlines():
        digest, relative = line.split("  ", 1)
        if digest != hashlib.sha256(repo("show", f"{args.commit}:{relative}")).hexdigest():
            raise RuntimeError(f"server file differs from Git: {relative}")
        inputs.append({"path": str(release / relative), "sha256": digest})
    argv = ["/usr/bin/python3", "-B", "-m", "experiments.ipa_eight.benchmark_coordinator",
            "--plan", str(release / PLAN), "--gpu", args.gpu, "--commit", args.commit]
    if args.scenarios:
        argv.extend(("--scenarios", *args.scenarios))
    if args.previous_job:
        argv.extend(("--previous-job", args.previous_job))
    request = {
        "schema": 1, "host": "zwlab-01", "uid": 1005, "user": "bwwu", "namespace": NAMESPACE,
        "deployment_sha256": DEPLOYMENT_SHA, "capture_version": args.commit, "job_id": args.job,
        "argv": argv, "cwd": str(release), "inputs": inputs, "timeout_seconds": args.timeout_seconds,
        "env": {"CUDA_VISIBLE_DEVICES": args.gpu, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false",
                "GRID_RUNNER_TRACE_MEMBERS": "1"},
    }
    with stage_directory() as temporary:
        local = Path(temporary) / "request.json"
        local.write_text(json.dumps(request, indent=2) + "\n")
        remote = ROOT / "requests" / f"{args.job}.{Path(temporary).name}.json"
        scp(local, remote)
        receipt = ssh(["/usr/bin/python3", "-I", "-S", "-B", runner, "submit", JOB_ROOT, remote])
        print(receipt, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    ship = actions.add_parser("deploy")
    launch = actions.add_parser("submit")
    query = actions.add_parser("query")
    for action in (ship, launch, query):
        action.add_argument("commit")
    ship.add_argument("receipt", type=Path)
    launch.add_argument("job")
    launch.add_argument("gpu")
    launch.add_argument("--scenarios", nargs="+")
    launch.add_argument("--previous-job")
    launch.add_argument("--timeout-seconds", type=int, required=True)
    query.add_argument("job")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.commit):
        parser.error("a full fixed Git commit is required")
    if hasattr(args, "job") and not re.fullmatch(r"ipa-eight-bench-[a-z0-9-]+", args.job):
        parser.error("invalid benchmark job ID")
    if getattr(args, "previous_job", None) and not re.fullmatch(r"ipa-eight-bench-[a-z0-9-]+", args.previous_job):
        parser.error("invalid earlier benchmark job ID")
    if args.action == "deploy":
        deploy(args.commit, args.receipt)
    elif args.action == "submit":
        submit(args)
    else:
        print(ssh(["/usr/bin/python3", "-I", "-S", "-B", runner_for(args.commit),
                   "query", Path(JOB_ROOT) / args.job]), end="")


if __name__ == "__main__":
    main()
