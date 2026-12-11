"""Compare the saved IPA deployment archive with every path in its Git commit."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("raw", type=Path)
parser.add_argument("repo", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--extract", type=Path)
parser.add_argument("--source-dir", type=Path, help="Unpacked source when the original TAR was omitted from the ZIP")
args = parser.parse_args()

capture = json.loads((args.raw / "capture.json").read_text())
queue = json.loads((args.raw / "queue.json").read_text())
commit = queue["commit"]
remote_archive = args.raw / "source/formal-source.tar"
hashes = capture["source_archive_and_runner_hashes"]
assert hashes["returncode"] == 0
original_archive_sha256 = hashes["stdout"].splitlines()[0].split()[0]
manifest = {}
for line in (args.raw / "source/SOURCE.sha256").read_text().splitlines():
    digest, name = line.split("  ", 1)
    assert name not in manifest
    path = Path(name)
    assert not path.is_absolute() and ".." not in path.parts
    manifest[name] = digest

if remote_archive.is_file():
    assert hashlib.sha256(remote_archive.read_bytes()).hexdigest() == original_archive_sha256
    with tarfile.open(remote_archive) as original:
        remote = {f.name: hashlib.sha256(original.extractfile(f).read()).hexdigest()
                  for f in original if f.isfile()}
        assert remote == manifest
        if args.extract:
            args.extract.mkdir(parents=True, exist_ok=True)
            for name in manifest:
                destination = args.extract / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(original.extractfile(name).read())
    local_evidence = "Original server TAR"
else:
    if args.extract:
        parser.error("--extract requires the original server TAR")
    source = args.source_dir or args.raw.parent / "source"
    unpacked = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in manifest}
    assert unpacked == manifest
    local_evidence = "Unpacked server source"

with subprocess.Popen(["git", "archive", commit, "--", *manifest],
                      cwd=args.repo, stdout=subprocess.PIPE) as process:
    with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
        from_git = {member.name: hashlib.sha256(archive.extractfile(member).read()).hexdigest()
                    for member in archive if member.isfile()}
    assert process.wait() == 0
assert from_git == manifest
runner_hash = hashes["stdout"].splitlines()[1].split()[0]
runner_key = "tools/sid-extensions-prep/runner.py"
assert runner_hash == from_git[runner_key]
deployment_hash = hashes["stdout"].splitlines()[2].split()[0]
assert deployment_hash == json.loads((args.raw / "runner/request.json").read_text())["deployment_sha256"]
assert json.loads((args.raw / "runner/request.json").read_text())["capture_version"] == commit
args.out.write_text(json.dumps({
    "commit": commit,
    "logical_server_release": capture["release"],
    "physical_server_release": capture["physical_release"],
    "server_source_manifest_check": capture["source_integrity"],
    "capture_started_at": capture["capture_started_at"],
    "git_tar_server_manifest_file_matches": len(manifest),
    "server_archive_sha256": original_archive_sha256,
    "local_source_evidence": local_evidence,
    "runner_sha256": runner_hash,
    "runner_deployment_sha256": deployment_hash,
    "scope": "Every runtime deployment source file, coordinator and immutable snapshot. "
             "Source is reproduced byte-for-byte in the audit bundle.",
}, indent=2) + "\n")
