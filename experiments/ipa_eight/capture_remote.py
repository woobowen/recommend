"""Stream a terminal IPA job's bounded evidence without copying model checkpoints."""

import io
import json
from pathlib import Path
import re
import sys
import tarfile
import time
import hashlib

JOBS = Path("/home/bwwu/grid-audits/sid-extensions-p0/jobs")
RUNS = Path("/data/bwwu/ipa-eight-20261209/runs")
BENCHMARKS = RUNS.with_name("benchmarks")
RUNNER_FILES = ("accepted.json", "attempt.json", "request.json", "status.json", "cleanup.json", "work.log",
                "supervisor.log", "members.jsonl")
EVIDENCE_SUFFIXES = {".json", ".jsonl", ".log", ".txt"}


def stream_evidence(job):
    if not re.fullmatch(r"ipa-eight-[a-z0-9-]+", job):
        raise ValueError("invalid IPA job ID")
    runner = JOBS / job
    run = (BENCHMARKS if job.startswith("ipa-eight-bench-") else RUNS) / job
    status = json.loads((runner / "status.json").read_text())
    if status["status"] in {"RUNNING", "ACCEPTED"}:
        raise ValueError("the runner has yet to reach a terminal state")
    files = {"runner/" + name: runner / name for name in RUNNER_FILES
             if (runner / name).is_file()}
    files.update({"run/" + path.relative_to(run).as_posix(): path
                  for path in run.rglob("*") if path.is_file() and not path.is_symlink()
                  and path.suffix in EVIDENCE_SUFFIXES})
    hashes = {}
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        for member, path in sorted(files.items()):
            data = path.read_bytes()
            hashes[member] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
            entry = tarfile.TarInfo(member)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
        manifest = {
            "job_id": job, "captured_unix": time.time(), "files": hashes,
            "runner": str(runner), "run": str(run),
            "excluded": "Large .pt model/optimizer state payloads stay on new-server; receipts describe them.",
        }
        content = json.dumps(manifest, indent=2, allow_nan=False).encode()
        entry = tarfile.TarInfo("manifest.json")
        entry.size = len(content)
        archive.addfile(entry, io.BytesIO(content))


if __name__ == "__main__":
    stream_evidence(sys.argv[1])
