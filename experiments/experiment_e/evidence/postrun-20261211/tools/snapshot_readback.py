#!/usr/bin/env python3
"""Read-only SHA-256 source identity check on the actual new-server worker snapshot."""
import hashlib
import json
from pathlib import Path
import sys

job = Path("/home/bwwu/grid-audits/sid-extensions-p0/jobs/e-formal-20261208-01")
request = json.loads((job / "request.json").read_bytes())
accepted = json.loads((job / "accepted.json").read_bytes())
release = Path(request["cwd"])
events = [json.loads(line) for line in (job / "output/llama/events.jsonl").open()]
snapshots = {Path(event["argv"][2]).parent for event in events if event["event"] == "stage_started"}
assert len(snapshots) == 1
snapshot = snapshots.pop()
sources = []
for entry in request["inputs"]:
    path = Path(entry["path"])
    if not path.is_relative_to(release):
        continue
    name = path.relative_to(release)
    if not (name.parent == Path(".") or name.parts[0] == "llama_native"):
        continue
    if name.suffix not in {".py", ".json", ".md"} or name.name.startswith(("grid", "verify_grid", "acquire_grid")):
        continue
    source = snapshot / name
    payload = source.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    assert digest == entry["sha256"], source
    sources.append({"path": name.as_posix(), "sha256": digest, "bytes": len(payload)})
runner = Path(accepted["runner_path"])
runner_payload = runner.read_bytes()
runner_sha = hashlib.sha256(runner_payload).hexdigest()
assert runner_sha == accepted["runner_sha256"]
if sys.argv[1] == "runner":
    sys.stdout.buffer.write(runner_payload)
else:
    print(json.dumps({"job_id": request["job_id"], "execution_commit": request["capture_version"],
                      "release_path": str(release), "actual_stage_snapshot": str(snapshot),
                      "snapshot_source_sha256_matches_request": sources,
                      "runner": {"path": str(runner), "sha256": runner_sha, "bytes": len(runner_payload)}},
                     indent=2))
