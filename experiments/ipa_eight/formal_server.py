"""Deploy and query a content-verified IPA campaign through Windows OpenSSH."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

from experiments.experiment_e.server import (
    DEPLOYMENT_SHA, JOB_ROOT, NAMESPACE, RUNNER, repo, scp, sha, ssh, stage_directory,
)
from .formal_dispatch import DATA, OUTER_SECONDS

RUNNER_SOURCE = "tools/sid-extensions-prep/runner.py"
FORMAL_ID = "ipa-formal-20261210-01"
EXPANDED_ID = "ipa-formal-eight-20261211-01"
CAMPAIGN = DATA / "formal-runs" / "ipa-72-grid-1-pu-20261210"
MIGRATION_RECEIPT = CAMPAIGN / "cutover" / "handoff.json"


def source_names(commit):
    listed = repo("ls-tree", "-r", "--name-only", "-z", commit,
                  "experiments/ipa_eight", "experiments/experiment_e").decode().split("\x00")
    subtrees = ("ipa_eight/grid_sources/", "ipa_eight/formal_grid_axes/",
                "experiment_e/llama_native/", "experiment_e/grid_native/")
    names = []
    for path in listed:
        relative = path.removeprefix("experiments/")
        if (relative.count("/") == 1 and Path(path).suffix in {".py", ".json"}) or relative.startswith(subtrees):
            names.append(path)
    names += ["experiments/ipa_eight/lifecycle/compile_workers.py",
              "experiments/ipa_eight/results/matrix.csv", RUNNER_SOURCE]
    return names


def runner_identity(commit):
    digest = hashlib.sha256(repo("show", f"{commit}:{RUNNER_SOURCE}")).hexdigest()
    return Path(RUNNER).with_name(f"runner-ipa-formal-{digest[:16]}.py"), digest


def verified_runner(commit):
    runner, wanted = runner_identity(commit)
    found = ssh(["sha256sum", runner, str(runner) + ".deployment.json"]).splitlines()
    if [line.split()[0] for line in found] != [wanted, DEPLOYMENT_SHA]:
        raise RuntimeError("versioned runner or deployment identity mismatch")
    return runner


def deploy(commit, receipt):
    release = DATA / "releases" / commit
    runner, runner_sha = runner_identity(commit)
    payload = repo("archive", commit, "--", *source_names(commit))
    hashes = {}
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        for member in archive:
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"unexpected Git archive member {member.name}")
            hashes[member.name] = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
    with stage_directory() as temporary:
        archive_path = Path(temporary) / "formal-source.tar"
        archive_path.write_bytes(payload)
        manifest = Path(temporary) / "SOURCE.sha256"
        manifest.write_text("".join(f"{digest}  {name}\n" for name, digest in hashes.items()))
        nonce = release.parent / f".{commit}-formal-{Path(temporary).name}"
        ssh(["mkdir", "-m", "700", nonce])
        scp(archive_path, nonce / archive_path.name)
        scp(manifest, nonce / manifest.name)
        checks = ssh(["bash", "-c", '''
set -euo pipefail
cd "$1"
tar -xf formal-source.tar
sha256sum -c SOURCE.sha256
test -z "$(find experiments tools -type l -print -quit)"
chmod -R a-w experiments tools
ln -sT "$1" "$2"
if test ! -e "$3"; then
    install -m 0500 "$2/$4" "$3.$$.partial"
    ln -T "$3.$$.partial" "$3"
    rm -- "$3.$$.partial"
fi
if test ! -e "$3.deployment.json"; then
    install -m 0400 "$5" "$3.deployment.json.$$.partial"
    ln -T "$3.deployment.json.$$.partial" "$3.deployment.json"
    rm -- "$3.deployment.json.$$.partial"
fi
''', "ipa-formal-deploy", nonce, release, runner, RUNNER_SOURCE, RUNNER + ".deployment.json"])
        if len(checks.splitlines()) != len(hashes):
            raise RuntimeError("incomplete deployment verification")
        verified_runner(commit)
        receipt.write_text(json.dumps({
            "commit": commit, "release": str(release), "release_physical": str(nonce),
            "archive_sha256": sha(archive_path), "runner": str(runner), "runner_sha256": runner_sha,
            "runner_deployment_sha256": DEPLOYMENT_SHA, "sources": hashes, "readback": checks,
        }, indent=2) + "\n")
    print(f"{release}: {len(hashes)} files verified; runner {runner}")


def submit(commit, job, kind, *, shared_uid=None, previous_job=None):
    runner = verified_runner(commit)
    release = DATA / "releases" / commit
    listing = ssh(["bash", "-c", 'set -eu; cd "$1"; sha256sum --quiet -c SOURCE.sha256; cat SOURCE.sha256',
                   "ipa-formal-inputs", release])
    if len(listing.splitlines()) != len(source_names(commit)):
        raise RuntimeError("server manifest has a different source count")
    inputs = []
    for line in listing.splitlines():
        digest, relative = line.split("  ", 1)
        if hashlib.sha256(repo("show", f"{commit}:{relative}")).hexdigest() != digest:
            raise RuntimeError(f"source receipt mismatch: {relative}")
        inputs.append({"path": str(release / relative), "sha256": digest})
    if {str(Path(item["path"]).relative_to(release)) for item in inputs} != set(source_names(commit)):
        raise RuntimeError("server manifest has a different source selection")
    base = ["/usr/bin/python3", "-B", "-m"]
    env = {"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
           "OPENBLAS_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false"}
    if kind == "launch":
        argv = [*base, "experiments.ipa_eight.formal_dispatch", "--commit", commit]
        if shared_uid is not None:
            name_uid = int(ssh(["id", "-u", "yychen"]).strip())
            if name_uid != shared_uid:
                raise RuntimeError(f"Requested GPU0 authorization UID does not match yychen: {name_uid}")
            argv += ["--share-gpu0-uid", str(shared_uid)]
        timeout = OUTER_SECONDS
    elif kind == "recover":
        argv = [*base, "experiments.ipa_eight.formal_dispatch", "--commit", commit,
                "--recover-from", previous_job]
        timeout = OUTER_SECONDS
    elif kind == "scope-handoff":
        argv = [*base, "experiments.ipa_eight.formal_scope_handoff", "--commit", commit,
                "--previous-job", previous_job]
        timeout = OUTER_SECONDS
    elif kind in {"expand", "resume-handoff"}:
        receipt = (MIGRATION_RECEIPT if kind == "expand"
                   else MIGRATION_RECEIPT.with_name(f"handoff-{job}.json"))
        argv = [*base, "experiments.ipa_eight.formal_handoff", "--commit", commit,
                "--migration-receipt", str(receipt)]
        if kind == "resume-handoff":
            argv += ["--previous-handoff", previous_job]
        timeout = OUTER_SECONDS
    else:
        argv = [*base, "experiments.ipa_eight.formal_dispatch_check", "--detached"]
        timeout = 180
        env["CUDA_VISIBLE_DEVICES"] = ""
    request = {
        "schema": 1, "host": "zwlab-01", "uid": 1005, "user": "bwwu", "namespace": NAMESPACE,
        "deployment_sha256": DEPLOYMENT_SHA, "capture_version": commit, "job_id": job,
        "argv": argv, "cwd": str(release), "inputs": inputs, "timeout_seconds": timeout, "env": env,
    }
    with stage_directory() as temporary:
        path = Path(temporary) / "request.json"
        path.write_text(json.dumps(request, indent=2) + "\n")
        remote = DATA / "requests" / f"{job}.{Path(temporary).name}.json"
        scp(path, remote)
        print(ssh(["/usr/bin/python3", "-I", "-S", "-B", runner, "submit", JOB_ROOT, remote]), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    deploy_cmd = commands.add_parser("deploy")
    deploy_cmd.add_argument("commit")
    deploy_cmd.add_argument("receipt", type=Path)
    for mode in ("launch", "expand", "resume-handoff", "recover", "scope-handoff",
                 "fixture", "query", "observe", "permit-gpu0-grid"):
        item = commands.add_parser(mode)
        item.add_argument("commit")
        if mode == "launch":
            item.add_argument("--share-gpu0-uid", type=int)
            item.add_argument("--authorize-formal", action="store_true", required=True)
        elif mode == "expand":
            item.add_argument("--authorize-formal", action="store_true", required=True)
        else:
            item.add_argument("job")
        if mode == "observe":
            item.add_argument("--active-only", action="store_true")
        if mode in {"resume-handoff", "recover", "scope-handoff"}:
            item.add_argument("previous_job")
        if mode == "permit-gpu0-grid":
            item.add_argument("--lab-sharing-confirmed", action="store_true", required=True)
    args = parser.parse_args()
    job = getattr(args, "job", EXPANDED_ID if args.action == "expand" else FORMAL_ID)
    if not re.fullmatch("[0-9a-f]{40}", args.commit) or not re.fullmatch(r"ipa-formal-[a-z0-9-]+", job):
        parser.error("use a full commit and a fixed ipa-formal job identity")
    if args.action == "deploy":
        deploy(args.commit, args.receipt)
    elif args.action == "query":
        print(ssh(["/usr/bin/python3", "-I", "-S", "-B", verified_runner(args.commit),
                   "query", Path(JOB_ROOT) / job]), end="")
    elif args.action == "observe":
        release = DATA / "releases" / args.commit
        flag = ["--active-only"] if args.active_only else []
        print(ssh(["bash", "-c", 'cd "$1" && shift && exec /usr/bin/python3 -B -m experiments.ipa_eight.formal_observe "$@"',
                   "ipa-formal-observe", release, job, *flag]), end="")
    elif args.action == "permit-gpu0-grid":
        release = DATA / "releases" / args.commit
        verified_runner(args.commit)
        code = ("import json,sys; from pathlib import Path; "
                "from experiments.ipa_eight.formal_dispatch import authorize_gpu0_share; "
                "print(json.dumps(authorize_gpu0_share(Path(sys.argv[1]),sys.argv[2]),indent=2))")
        print(ssh(["bash", "-c", 'cd "$1" && exec /usr/bin/python3 -B -c "$2" "$3" "$4"',
                   "ipa-formal-permit-gpu0", release, code, CAMPAIGN, job]), end="")
    elif args.action in {"resume-handoff", "recover", "scope-handoff"}:
        if not re.fullmatch(r"ipa-formal-[a-z0-9-]+", args.previous_job) or args.previous_job == job:
            parser.error("recovery requires a distinct verified predecessor job ID")
        submit(args.commit, job, args.action, previous_job=args.previous_job)
    else:
        submit(args.commit, job, args.action, shared_uid=getattr(args, "share_gpu0_uid", None))


if __name__ == "__main__":
    main()
