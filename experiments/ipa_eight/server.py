"""Publish a checked IPA source export and submit it to the existing runner."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile

from experiments.experiment_e.server import (
    DEPLOYMENT_SHA, JOB_ROOT, NAMESPACE, RUNNER, RUNNER_SHA, repo, scp, sha, ssh, stage_directory,
)

ROOT = Path("/data/bwwu/ipa-eight-20261209")
SOURCE_PATHS = ("experiments/experiment_e", "experiments/ipa_eight")


def deploy(commit, output):
    release = ROOT / "releases" / commit
    with stage_directory() as temporary:
        transfer = Path(temporary) / "ipa-sources.tar"
        transfer.write_bytes(repo("archive", commit, *SOURCE_PATHS))
        sources = {}
        with tarfile.open(transfer) as tar:
            for member in tar:
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f"unexpected source member {member.name}")
                sources[member.name] = hashlib.sha256(tar.extractfile(member).read()).hexdigest()
        manifest = Path(temporary) / "SOURCE.sha256"
        manifest.write_text("".join(f"{digest}  {name}\n" for name, digest in sources.items()))
        ssh(["mkdir", "-p", release.parent, ROOT / "requests"])
        nonce = release.parent / f".{commit}-{Path(temporary).name}"
        ssh(["mkdir", "-m", "700", nonce])
        scp(transfer, nonce / transfer.name)
        scp(manifest, nonce / manifest.name)
        readback = ssh(["bash", "-c", '''
set -euo pipefail
cd "$1"
tar -xf ipa-sources.tar
sha256sum -c SOURCE.sha256
test -z "$(find experiments -type l -print -quit)"
ln -sT "$1" "$2"
''', "ipa-deploy", nonce, release])
        if len(readback.splitlines()) != len(sources):
            raise RuntimeError("incomplete server deployment verification")
        output.write_text(json.dumps({"commit": commit, "release": str(release),
                                     "archive_sha256": sha(transfer), "sources": sources,
                                     "readback": readback}, indent=2) + "\n")


def submit(args):
    release = ROOT / "releases" / args.commit
    actual = ssh(["sha256sum", RUNNER, RUNNER + ".deployment.json"])
    if [line.split()[0] for line in actual.splitlines()] != [RUNNER_SHA, DEPLOYMENT_SHA]:
        raise RuntimeError("existing runner identity differs")
    listing = ssh(["bash", "-c", 'set -e; cd "$1"; sha256sum --quiet -c SOURCE.sha256; cat SOURCE.sha256',
                   "ipa-job-inputs", release])
    inputs = []
    for line in listing.splitlines():
        digest, relative = line.split("  ", 1)
        if digest != hashlib.sha256(repo("show", f"{args.commit}:{relative}")).hexdigest():
            raise RuntimeError(f"server file differs from Git: {relative}")
        inputs.append({"path": str(release / relative), "sha256": digest})
    argv = ["/usr/bin/python3", "-B", "-m", "experiments.ipa_eight.run_queue", "--units", *args.units,
            "--gpu", args.gpu, "--commit", args.commit]
    if args.methods:
        argv.extend(("--methods", *args.methods))
    request = {
        "schema": 1, "host": "zwlab-01", "uid": 1005, "user": "bwwu", "namespace": NAMESPACE,
        "deployment_sha256": DEPLOYMENT_SHA, "capture_version": args.commit, "job_id": args.job,
        "argv": argv, "cwd": str(release), "inputs": inputs, "timeout_seconds": args.timeout_seconds,
        "env": {"CUDA_VISIBLE_DEVICES": args.gpu, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false"},
    }
    with stage_directory() as temporary:
        local = Path(temporary) / "request.json"
        local.write_text(json.dumps(request, indent=2) + "\n")
        remote = ROOT / "requests" / f"{args.job}.{Path(temporary).name}.json"
        scp(local, remote)
        print(ssh(["/usr/bin/python3", "-I", "-S", "-B", RUNNER, "submit", JOB_ROOT, remote]), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    ship = action.add_parser("deploy")
    ship.add_argument("commit")
    ship.add_argument("output", type=Path)
    launch = action.add_parser("submit")
    launch.add_argument("commit")
    launch.add_argument("job")
    launch.add_argument("gpu")
    launch.add_argument("--units", nargs="+", required=True)
    launch.add_argument("--methods", nargs="+")
    launch.add_argument("--timeout-seconds", required=True, type=int)
    query = action.add_parser("query")
    query.add_argument("job")
    args = parser.parse_args()
    if hasattr(args, "commit") and not re.fullmatch("[0-9a-f]{40}", args.commit):
        parser.error("use an immutable full Git commit")
    if hasattr(args, "job") and not re.fullmatch(r"ipa-eight-[a-z0-9-]+", args.job):
        parser.error("invalid IPA job identifier")
    if args.action == "deploy":
        deploy(args.commit, args.output)
    elif args.action == "submit":
        submit(args)
    else:
        print(ssh(["/usr/bin/python3", "-I", "-S", "-B", RUNNER, "query", Path(JOB_ROOT) / args.job]),
              end="")


if __name__ == "__main__":
    main()
