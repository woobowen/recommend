"""Emit a bounded, non-atomic IPA evidence tar to stdout on new-server."""
import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tarfile

DATA = Path("/data/bwwu/ipa-eight-20261209")
CAMPAIGN = DATA / "formal-runs/ipa-72-grid-1-pu-20261210"
RUNNERS = Path("/home/bwwu/grid-audits/sid-extensions-p0/jobs")
ORIGINAL = "ipa-formal-20261210-01"
E_JOB = "e-formal-20261208-01"


def utc():
    return datetime.now(timezone.utc).isoformat()


def add(archive, name, body):
    member = tarfile.TarInfo(name)
    member.size = len(body)
    member.mode = 0o600
    archive.addfile(member, BytesIO(body))


class Capture:
    def __init__(self, archive, start, end):
        self.archive = archive
        self.start = start
        self.end = end
        self.manifest = {}

    def raw(self, path, name, *, jsonl=False, interval=False):
        if name in self.manifest:
            return None
        try:
            with path.open("rb") as stream:
                info = os.fstat(stream.fileno())
                body = stream.read(info.st_size)
        except FileNotFoundError:
            return None
        original_length = len(body)
        lines = None
        if jsonl:
            body = body[:body.rfind(b"\n") + 1]
        if interval:
            selected = []
            for index, line in enumerate(body.splitlines(keepends=True), 1):
                entry = json.loads(line)
                if self.start <= datetime.fromisoformat(entry["at"]) <= self.end:
                    selected.append((index, line))
            body = b"".join(line for _, line in selected)
            lines = {"first": selected[0][0] if selected else None,
                     "last": selected[-1][0] if selected else None, "count": len(selected)}
        add(self.archive, name, body)
        self.manifest[name] = {
            "source": str(path), "bytes_at_open": info.st_size, "bytes_read": original_length,
            "bytes_copied": len(body), "mtime_ns_at_open": info.st_mtime_ns,
            "sha256": hashlib.sha256(body).hexdigest(), "captured_at": utc(),
            "selection": "timestamp-selected complete source lines" if interval else (
                "all complete lines at open" if jsonl else "file prefix at open"
            ),
            "source_lines": lines,
        }
        return body

    def file(self, base, name, filename):
        return self.raw(base / filename, f"{name}/{filename}", jsonl=filename.endswith(".jsonl"))

    def attempt(self, base, name, family, *, detailed=False):
        for filename in ("job.json", "identity.json", "result.json", "resume.json", "progress.json",
                         "failure.json", "pause.request"):
            self.file(base, name, filename)
        if not detailed:
            return
        for filename in ("worker.log", "updates.jsonl", "route_audit.json", "effective.json",
                         "first-update-audit.json", "status.json", "pipeline.json", "phase_request.json",
                         "phase_admit.json", "selected.json"):
            self.file(base, name, filename)
        if family == "grid":
            for path in sorted(base.glob("validation-*/validation.json")):
                self.file(base, name, path.relative_to(base).as_posix())
            for path in sorted(base.glob("evaluation/*/*/metrics.json")):
                self.file(base, name, path.relative_to(base).as_posix())
            return
        for stage in sorted(base.glob("stages/*")):
            for filename in ("worker.log", "updates.jsonl", "launch.json", "request.json", "stage_exit.json",
                             "first_update_parameter_delta.json", "restored.json", "route_audit.json",
                             "worker_progress.json", "identity.json", "receipt.json", "failure.json"):
                self.file(base, name, (stage / filename).relative_to(base).as_posix())
            if stage.name.startswith("validation-"):
                path = stage / "native/Normal/predictions.jsonl"
                self.file(base, name, path.relative_to(base).as_posix())

    def save(self, job, commit):
        begun = utc()
        queue = json.loads(self.raw(CAMPAIGN / "queue.json", "campaign/latest-queue.json"))
        if queue["job_id"] != job or queue["commit"] != commit:
            raise ValueError("Capture read a different active campaign")
        self.raw(CAMPAIGN / "matrix.json", "campaign/matrix.json")
        self.file(CAMPAIGN, "campaign", "gpu0-grid-share.json")
        for filename in ("events.jsonl", "resources.jsonl"):
            self.raw(CAMPAIGN / filename, f"campaign/{filename}", jsonl=True, interval=True)
        for path in sorted((CAMPAIGN / "cutover").glob("*")):
            if path.name.startswith("."):
                continue
            self.file(path.parent, "cutover", path.name)
        for runtime in (ORIGINAL, job):
            root = RUNNERS / runtime
            for filename in ("request.json", "accepted.json", "attempt.json", "status.json",
                             "cleanup.json", "work.log", "supervisor.log"):
                self.file(root, f"runner/{runtime}", filename)
        self.file(RUNNERS / E_JOB, f"runner/{E_JOB}", "status.json")
        for source in (commit, queue["migration"]["original_commit"]):
            self.file(DATA / "releases" / source, f"releases/{source}", "SOURCE.sha256")
        for experiment, status in queue["jobs"].items():
            for attempt in status["attempts"]:
                if not attempt.get("path"):
                    continue
                path = Path(attempt["path"])
                if path.parent != CAMPAIGN / "jobs" / experiment:
                    raise ValueError("Queue attempt is outside the formal job directory")
                ended = attempt.get("ended_at")
                detailed = (experiment.startswith("llama-")
                            or attempt.get("migration_observation") or ended is None
                            or datetime.fromisoformat(ended) >= self.start)
                if detailed or status["state"] == "COMPLETE" and attempt is status["attempts"][-1]:
                    self.attempt(path, f"attempts/{experiment}/{path.name}",
                                 experiment.partition("-")[0], detailed=detailed)
        add(self.archive, "files.json", json.dumps({
            "observed_from_utc": begun, "observed_through_utc": utc(),
            "telemetry_start_inclusive": self.start.isoformat(),
            "telemetry_end_inclusive": self.end.isoformat(),
            "scope": "Read-only capture of bounded source files. Individual file reads are non-atomic.",
            "files": self.manifest,
        }, indent=2).encode() + b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("commit")
    parser.add_argument("start")
    parser.add_argument("end")
    args = parser.parse_args()
    start, end = map(datetime.fromisoformat, (args.start, args.end))
    if start >= end:
        parser.error("Start must precede end")
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        Capture(archive, start, end).save(args.job, args.commit)
