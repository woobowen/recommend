"""Read-only formal-scene capture, sent to the server on stdin."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import subprocess

job = "ipa-formal-eight-20261211-01"
old = "ipa-formal-20261210-01"
spool = Path("/home/bwwu/grid-audits/sid-extensions-p0/jobs")
root = Path("/data/bwwu/ipa-eight-20261209/formal-runs/ipa-72-grid-1-pu-20261210")
llamas = ("llama-letter-instruments-a0-42-pu", "llama-letter-instruments-a0-42-qu")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None


def stat(path):
    try:
        sample = path.stat()
        return {"bytes": sample.st_size, "mtime_ns": sample.st_mtime_ns}
    except FileNotFoundError:
        return None


def stage_data(path):
    identity = read(path / "identity.json")
    effective = read(path / "effective.json")
    stage = path / "stages" / "train-000064"
    log = stage / "updates.jsonl"
    if log.exists() and log.stat().st_size <= 1_000_000:
        captured = log.read_bytes()
        lines = captured.splitlines(keepends=True)
        log_summary = {"bytes": len(captured), "sha256": hashlib.sha256(captured).hexdigest(),
                       "path": str(log), "partial_trailing_bytes": [
                           x.decode("utf-8", errors="replace") for x in lines if not x.endswith(b"\n")],
                       "updates": [json.loads(x) for x in lines if x.endswith(b"\n")]}
    else:
        log_summary = {"path": str(log), "stat": stat(log), "updates": []}
    return {"identity": read(stage / "identity.json") or identity,
            "effective": {k: effective[k] for k in ("method", "job_id", "source_commit", "seed",
                "replay_ratio_tolerance", "updates", "batch", "group", "candidate_chunk",
                "lr", "warmup", "grad_clip", "lambda_ntp", "beta", "epsilon", "training_schedule_sha256")}
                if effective and "method" in effective else None,
            "stage_launch": read(stage / "launch.json"), "update_records": log_summary,
            "parameter_delta": read(stage / "first_update_parameter_delta.json"),
            "progress": read(stage / "worker_progress.json"), "stage_receipt": read(stage / "receipt.json"),
            "stage_route_audit": read(stage / "route_audit.json"),
            "first_validation_receipt": read(path / "stages/validation-000064/receipt.json")}


started = now()
status = read(spool / job / "status.json")
queue = read(root / "queue.json")
old_status = read(spool / old / "status.json")
active = {}
if queue["job_id"] == job:
    for name, cell in queue["jobs"].items():
        if cell["state"] != "ACTIVE":
            continue
        attempt = cell["attempts"][-1]
        path = Path(attempt["path"])
        item = {"gpu": attempt["gpu"], "attempt": str(path), "token": attempt["token"],
                "source_commit": cell["source_commit"], "configured": read(path / "job.json"),
                "process": attempt.get("process")}
        if name.startswith("grid-"):
            item["progress"] = read(path / "progress.json")
            if item["progress"] and "last_update" in item["progress"]:
                item["progress"].pop("last_update")
            item["resume"] = read(path / "resume.json")
        else:
            item["status"] = read(path / "status.json")
            item["phase_request"] = read(path / "phase_request.json")
            item["phase_admit"] = read(path / "phase_admit.json")
        if name == llamas[1]:
            item["first_train_stage"] = stage_data(path)
        active[name] = item
old_first = root / "jobs" / llamas[0] / "attempt-001" / "stages" / "train-000064" / "identity.json"
old_identity = read(old_first) or {}
old_assets = old_identity.get("assets", {})
comparison = {"path": str(old_first), "source_commit": old_identity.get("source_commit"),
              "reference_initial_trainables_sha256": old_assets.get("reference_initial_trainables_sha256"),
              "schedule_sha256": old_identity.get("schedule_sha256")}
fresh = subprocess.check_output([
    "/usr/bin/nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used,memory.free,utilization.gpu",
    "--format=csv,noheader,nounits"], text=True).splitlines()
apps = subprocess.check_output([
    "/usr/bin/nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
    "--format=csv,noheader,nounits"], text=True).splitlines()
print(json.dumps({
    "scope": "independent read-only non-atomic remote sample; stdout is the raw capture",
    "capture_started": started, "capture_ended": now(), "queue_updated_at": queue.get("updated_at"),
    "queue_job": queue["job_id"], "new_runner": status, "active": active,
    "old_runner_status": old_status.get("status"),
    "old_runner_cleanup_verified": old_status.get("cleanup", {}).get("verified"),
    "job_counts": dict(Counter((v["state"] for k, v in queue["jobs"].items() if k.startswith("grid-")))),
    "llama_statuses": {k: v["state"] for k, v in queue["jobs"].items() if k.startswith("llama-")},
    "original_pu_first_train_identity": comparison, "gpu_csv": fresh, "gpu_apps_csv": apps, "sampled_host": queue.get("resources", {}).get("host"),
}, ensure_ascii=False))
