"""Extract dated resource extrema from one bounded read of the formal campaign log."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path

CAMPAIGN = Path("/data/bwwu/ipa-eight-20261209/formal-runs/ipa-72-grid-1-pu-20261210")
CAPTURE_AT = datetime.now(timezone.utc).isoformat()


def consume(path):
    digest = sha256()
    with path.open("rb") as stream:
        stop = os.fstat(stream.fileno()).st_size
        complete_bytes = 0
        count = 0
        first = last = None
        while stream.tell() < stop:
            line = stream.readline(stop - stream.tell())
            if not line.endswith(b"\n"):
                break
            record = json.loads(line)
            count += 1
            complete_bytes += len(line)
            digest.update(line)
            first = first or record["at"]
            last = record["at"]
            yield count, record
    yield None, {"source": str(path), "bytes_at_open": stop, "complete_bytes": complete_bytes,
                 "complete_line_count": count, "first_at": first, "last_at": last,
                 "complete_range_sha256": digest.hexdigest()}


queue_file = CAMPAIGN / "queue.json"
queue_bytes = queue_file.read_bytes()
queue = json.loads(queue_bytes)
markers = {a["token"]: (job.split("-", 1)[0], job) for job, item in queue["jobs"].items()
           for a in item["attempts"] if a.get("token")}

cards = {}
both_cards_max_count = {}
host_oom_counts = Counter()
host_bad_safety_count = 0
for line, rec in consume(CAMPAIGN / "resources.jsonl"):
    if line is None:
        history = rec
        break
    host = rec["host"]
    host_oom_counts[host["vmstat"].get("oom_kill")] += 1
    host_bad_safety_count += rec.get("host_safe") is False
    totals = Counter()
    for uuid, gpu in rec["gpus"].items():
        apps = {"grid": [], "llama": [], "other": []}
        for app in gpu["apps"]:
            key, job = markers.get(app.get("marker"), ("other", None))
            apps[key].append((app["used"], job))
        own = {key: [app for app in values if app[1] is not None] for key, values in apps.items()}
        computed = {
            "device_used_mib": gpu["used"], "device_free_mib": gpu["free"],
            "utilization_percent": gpu["util"],
            "grid_processes": len(apps["grid"]), "llama_processes": len(apps["llama"]),
            "other_processes": len(apps["other"]),
            "grid_max_process_mib": max((a[0] for a in apps["grid"]), default=0),
            "llama_max_process_mib": max((a[0] for a in apps["llama"]), default=0),
            "grid_total_mib": sum(a[0] for a in apps["grid"]),
            "llama_total_mib": sum(a[0] for a in apps["llama"]),
            "other_total_mib": sum(a[0] for a in apps["other"]),
        }
        for field in ("grid_processes", "llama_processes", "other_processes",
                      "grid_total_mib", "llama_total_mib", "other_total_mib"):
            totals[field] += computed[field]
        card = cards.setdefault(uuid, {"index": gpu["index"], "total_mib": gpu["total"], "extrema": {}})
        extrema = card["extrema"]
        for field, value in computed.items():
            previous = extrema.get(field)
            improves = previous is None or (value < previous["value"] if field == "device_free_mib"
                                             else value > previous["value"])
            if improves:
                extrema[field] = {
                    "value": value, "line": line, "time": rec["at"], "sample": computed,
                    "tracked_worker_cells": {family: sorted({job for _, job in values}) for family, values in own.items()
                                             if values},
                }
    for field, value in totals.items():
        if value > both_cards_max_count.get(field, {}).get("value", -1):
            both_cards_max_count[field] = {"value": value, "line": line, "time": rec["at"]}

event_counts = Counter()
admission_counts = Counter()
failures_and_recoveries = []
coordinator_receipts = []
for line, rec in consume(CAMPAIGN / "events.jsonl"):
    if line is None:
        event_meta = rec
        break
    event = rec["event"]
    event_counts[event] += 1
    if event == "admission_state":
        admission_counts[rec["reason"]] += 1
    if event in ("queue_started", "queue_stopped", "execution_scope_adopted"):
        coordinator_receipts.append({"line": line, **rec})
    if (event == "worker_exit" and rec.get("state") != "COMPLETE") or event.startswith(("retry", "oom")):
        failures_and_recoveries.append({"line": line, **rec})

print(json.dumps({
    "capture_started_at": CAPTURE_AT, "capture_finished_at": datetime.now(timezone.utc).isoformat(),
    "queue_identity": {"updated_at": queue["updated_at"], "sha256": sha256(queue_bytes).hexdigest()},
    "resource_log": history, "event_log": event_meta,
    "method": "Read fixed bytes through each final complete JSONL line. Group NVIDIA compute apps "
              "by recorded campaign attempt marker. Unmatched includes preflight, other jobs and accounts. "
              "Device memory extrema are sampled, and are not torch allocator or continuous peaks.",
    "cards": cards, "both_cards_extrema": both_cards_max_count,
    "host_oom_counters_observed": dict(host_oom_counts), "host_unsafe_samples": host_bad_safety_count,
    "event_counts": dict(event_counts), "admission_reason_event_counts": dict(admission_counts),
    "coordinator_receipts": coordinator_receipts, "failure_recovery_events": failures_and_recoveries,
}, indent=2, ensure_ascii=False, allow_nan=False))
