"""Retrieve the runner's exact small artifacts, logs and checkpoint digests."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

from server import JOB_ROOT, RUNNER, SSH_OPTS, ssh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"experiment-e-[a-z0-9-]+", args.job):
        parser.error("expected a task-local Experiment E job ID")
    remote = Path(JOB_ROOT) / args.job
    query = ssh(["/usr/bin/python3", "-I", "-S", "-B", RUNNER, "query", remote])
    status = json.loads(query)
    if status["supervisor_alive"] or status["workgroup_live"]:
        raise RuntimeError("job still active, export its terminal snapshot after completion")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "query.json").write_text(query)
    archive = args.output / "transfer.tar.gz"
    # Tar writes only our small immutable job artifacts. Large checkpoint bytes stay on the
    # server, with their exact member identities in the runner's terminal artifact manifest.
    cmd = f"tar -C {remote} --exclude='*.pt' --exclude='*.tmp' --exclude='./.*' -czf - ."
    with archive.open("xb") as target:
        subprocess.run(["ssh.exe", *SSH_OPTS, "new-server", cmd], stdout=target, check=True)
    expected = {record["path"]: record for record in status.get("artifacts", [])
                if not record["path"].endswith((".pt", ".tmp"))}
    collected = set()
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            path = Path(member.name)
            if member.isdir():
                continue
            if not member.isfile() or path.is_absolute() or ".." in path.parts or str(path) in collected:
                raise ValueError(f"unexpected member {member.name}")
            collected.add(str(path))
            contents = source.extractfile(member)
            output = args.output / path
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as target:
                shutil.copyfileobj(contents, target)
            if str(path) in expected:
                with output.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                record = expected[str(path)]
                if output.stat().st_size != record["bytes"] or digest != record["sha256"]:
                    raise ValueError(f"runner artifact mismatch {path}")
    if expected.keys() - collected:
        raise ValueError(f"missing runner artifacts {expected.keys() - collected}")
    archive.unlink()  # The archive was an expendable transfer of verified originals.
    print(json.dumps({"status": status["status"], "retrieved_members": len(collected)}))


if __name__ == "__main__":
    main()
