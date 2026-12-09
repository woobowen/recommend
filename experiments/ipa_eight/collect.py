"""Retrieve, independently validate and unpack the detached runner evidence."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import tarfile
import tempfile

from experiments.experiment_e.server import SSH_OPTS


def collect(job, destination):
    script = Path(__file__).with_name("capture_remote.py")
    argv = ["ssh.exe", *SSH_OPTS, "new-server", shlex.join(["/usr/bin/python3", "-B", "-", job])]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".ipa-capture-") as temporary:
        scratch = Path(temporary)
        archive_path = scratch / "capture.tar.gz"
        with archive_path.open("wb") as handle:
            subprocess.run(argv, input=script.read_bytes(), stdout=handle, check=True)
        unpack = scratch / "verified"
        unpack.mkdir()
        with tarfile.open(archive_path, "r:gz") as archive:
            manifest = json.load(archive.extractfile("manifest.json"))
            expected = manifest["files"]
            members = archive.getmembers()
            if (manifest["job_id"] != job or len(members) != len(expected) + 1
                    or set(archive.getnames()) != set(expected) | {"manifest.json"}):
                raise ValueError("evidence archive identity or coverage differs")
            for member in members:
                path = PurePosixPath(member.name)
                if not member.isfile() or path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"invalid archive member {member.name}")
                data = archive.extractfile(member).read()
                if member.name in expected:
                    check = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                    if check != expected[member.name]:
                        raise ValueError(f"evidence member differs: {member.name}")
                target = unpack / path
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(data)
        unpack.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    collect(args.job, args.destination)
