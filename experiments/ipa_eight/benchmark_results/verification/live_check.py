"""Read a benchmark's current coordinator stage and recent complete update records."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time

job = sys.argv[1]
if not re.fullmatch(r"ipa-eight-bench-[a-z0-9-]+", job):
    raise ValueError("invalid benchmark job")
base = Path("/data/bwwu/ipa-eight-20261209/benchmarks") / job
runner = Path("/home/bwwu/grid-audits/sid-extensions-p0/jobs") / job
status = json.loads((runner / "status.json").read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True)
            if line.endswith("\n")] if path.is_file() else []


events = rows(base / "coordinator.jsonl")
name = next((e["scenario"] for e in reversed(events) if e["event"] == "scenario_start"), None)
steps = {}
if name:
    for path in sorted((base / name).rglob("updates.jsonl")):
        items = rows(path)
        if items:
            steps[str(path.parent.relative_to(base))] = [items[-1]["step"], items[-1]["phase"]]
with (base / "resources.jsonl").open("rb") as handle:
    size = (base / "resources.jsonl").stat().st_size
    handle.seek(max(0, size-65536))
    tail = handle.read().splitlines(keepends=True)
sample = next((json.loads(line) for line in reversed(tail[1:]) if line.endswith(b"\n")), {})
device = next((d for d in sample.get("devices", []) if d["uuid"] == sample["gpu_uuid"]), {})
print(json.dumps({
    "checked_at": datetime.now(timezone.utc).isoformat(),
    "status": status["status"], "exit_code": status.get("exit_code"), "scenario": name,
    "last_event": events[-1]["event"], "completed_steps": steps,
    "board": device, "host_memory": sample.get("host_memory"),
    "output_disk_free_B": sample.get("output_disk_free_bytes"),
    "sample_age_s": time.time() - sample["unix_ns"]/1e9 if sample else None,
    "finished": [[e["scenario"], e["outcome"]] for e in events if e["event"] == "scenario_result"],
    "cleanup_verified": status.get("cleanup", {}).get("verified"),
}))
