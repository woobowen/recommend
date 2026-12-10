"""Install the versioned lifecycle verifier and submit its two fixed requests."""

import argparse
import json
from pathlib import Path
import shutil

from experiments.experiment_e.server import (
    DEPLOYMENT_SHA, JOB_ROOT, NAMESPACE, scp, sha, ssh, stage_directory,
)

from .recheck import CHECKPOINT, HISTORICAL_COMMIT

BASE = Path("/home/bwwu/grid-audits/sid-extensions-p0")
DATA = Path("/data/bwwu/ipa-eight-20261209")
RELEASE = DATA / "releases" / HISTORICAL_COMMIT
SOURCE = Path(__file__).resolve().parents[3] / "tools/sid-extensions-prep/runner.py"
RECHECK = Path(__file__).with_name("recheck.py")
HELPER = RECHECK.with_name("compile_workers.py")


def install(local, remote, stage):
    destination = stage / local.name
    shutil.copyfile(local, destination)
    pending = remote.with_name(f".{remote.name}.{stage.name}.pending")
    scp(destination, pending)
    return ssh(["bash", "-c", """set -euo pipefail
if ! ln "$1" "$2" 2>/dev/null; then cmp -s "$1" "$2"; fi
rm -- "$1"
sha256sum "$2"
""", "verify-immutable-deployment", pending, remote])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("gpu")
    parser.add_argument("normal_job")
    parser.add_argument("failed_job")
    parser.add_argument("--close-pool", action="store_true")
    args = parser.parse_args()
    runner = BASE / "scripts" / f"runner-{sha(SOURCE)[:16]}.py"
    evaluator = DATA / "requests" / f"lifecycle-recheck-{sha(RECHECK)[:16]}.py"
    original_deployment = BASE / "scripts" / "runner-398768a732bbfebd.py.deployment.json"
    new_deployment = runner.with_suffix(".py.deployment.json")
    with stage_directory() as temp:
        stage = Path(temp)
        install(SOURCE, runner, stage)
        install(RECHECK, evaluator, stage)
        verified = ssh(["bash", "-c", """set -euo pipefail
if ! ln "$1" "$2" 2>/dev/null; then cmp -s "$1" "$2"; fi
sha256sum "$2" "$3" "$4"
""", "verify-runner", original_deployment, new_deployment, runner, evaluator])
        if [line.split()[0] for line in verified.splitlines()] != [DEPLOYMENT_SHA, sha(SOURCE), sha(RECHECK)]:
            raise ValueError("versioned server runner or verifier differs from local source")
        (args.evidence / (args.normal_job + ".deployment.txt")).write_text(verified)
        source_manifest = ssh(["cat", RELEASE / "SOURCE.sha256"])
        inputs = [{"path": str(evaluator), "sha256": sha(RECHECK)}]
        if args.close_pool:
            helper = DATA / "requests" / f"lifecycle-compile-workers-{sha(HELPER)[:16]}.py"
            helper_readback = install(HELPER, helper, stage)
            if helper_readback.split()[0] != sha(HELPER):
                raise ValueError("server lifecycle cleanup helper differs from local source")
            inputs.append({"path": str(helper), "sha256": sha(HELPER)})
        for line in source_manifest.splitlines():
            digest, name = line.split("  ", 1)
            inputs.append({"path": str(RELEASE / name), "sha256": digest})
        prior_identity = json.loads(ssh(["cat", CHECKPOINT.with_name("checkpoint-2.json")]))
        # Historical checkpoint is read-only. Pin its already verified digest
        # directly in the runner request as it is the only checkpoint read.
        inputs.append({"path": str(CHECKPOINT), "sha256": prior_identity["sha256"]})
        for job, failure in [(args.normal_job, False), (args.failed_job, True)]:
            argv = ["/usr/bin/python3", "-B", str(evaluator), "--gpu", args.gpu]
            if args.close_pool:
                argv.extend(("--shutdown-helper", str(helper)))
            if failure:
                argv.append("--fail-child")
            request = {
                "schema": 1, "host": "zwlab-01", "uid": 1005, "user": "bwwu",
                "namespace": NAMESPACE, "deployment_sha256": DEPLOYMENT_SHA,
                "capture_version": HISTORICAL_COMMIT, "job_id": job, "argv": argv,
                "cwd": str(RELEASE), "inputs": inputs, "timeout_seconds": 600 if not failure else 90,
                "env": {"CUDA_VISIBLE_DEVICES": args.gpu if not failure else "",
                        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                        "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false",
                        "GRID_RUNNER_TRACE_MEMBERS": "1"},
            }
            local = args.evidence / (job + ".request.json")
            local.write_text(json.dumps(request, indent=2) + "\n")
            remote = DATA / "requests" / (job + ".json")
            install(local, remote, stage)
            receipt = ssh(["/usr/bin/python3", "-I", "-S", "-B", runner, "submit", JOB_ROOT, remote])
            (args.evidence / (job + ".submission.json")).write_text(receipt)
            print(job, json.loads(receipt)["status"], flush=True)


if __name__ == "__main__":
    main()
