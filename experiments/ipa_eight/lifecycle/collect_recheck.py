"""Read back terminal lifecycle jobs and verify every exported evidence file."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

from experiments.experiment_e.server import JOB_ROOT, SSH_OPTS, sha, ssh, stage_directory


def collect(job_id, runner, destination):
    job = Path(JOB_ROOT) / job_id
    argv = ["/usr/bin/python3", "-I", "-S", "-B", runner]
    query = ssh([*argv, "query", job])
    state = json.loads(query)
    if state["status"] in {"ACCEPTED", "RUNNING"}:
        return state["status"]
    destination.mkdir()
    (destination / "terminal-query.json").write_text(query)
    raw = ssh([*argv, "export", job])
    (destination / "export-receipt.json").write_text(raw)
    export = json.loads(raw)
    with stage_directory() as stage:
        transfer = Path(stage) / "evidence.tar.gz"
        target = subprocess.check_output(["wslpath", "-w", str(transfer)], text=True).strip()
        subprocess.run(["scp.exe", *SSH_OPTS, f"new-server:{export['path']}", target],
                       check=True)
        if sha(transfer) != export["sha256"] or transfer.stat().st_size != export["bytes"]:
            raise ValueError("remote evidence archive and acquired bytes differ")
        with tarfile.open(transfer) as bundle:
            manifest = json.load(bundle.extractfile("export-manifest.json"))
            expected = {entry["path"]: entry for entry in manifest["files"]}
            files = [member for member in bundle.getmembers() if member.name != "export-manifest.json"]
            if set(expected) != {member.name for member in files} or len(expected) != len(files):
                raise ValueError("remote manifest and archive membership differ")
            for member in files:
                path = Path(member.name)
                if path.is_absolute() or ".." in path.parts or not member.isfile():
                    raise ValueError(f"unsafe or unexpected archive entry {member.name}")
                data = bundle.extractfile(member).read()
                entry = expected[member.name]
                if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
                    raise ValueError(f"evidence digest differs for {member.name}")
                output = destination / path
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(data)
            (destination / "export-manifest.json").write_bytes(bundle.extractfile("export-manifest.json").read())
    return state["status"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner")
    parser.add_argument("evidence", type=Path)
    parser.add_argument("job_ids", nargs="+")
    args = parser.parse_args()
    for job_id in args.job_ids:
        print(job_id, collect(job_id, args.runner, args.evidence / job_id), flush=True)
