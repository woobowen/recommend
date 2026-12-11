"""Capture bounded native training and resource evidence from an active IPA campaign."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from experiments.experiment_e.server import JOB_ROOT
from .formal_dispatch import gpu_snapshot, proc_identity, read, utc
from .formal_server import CAMPAIGN

CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")
E_JOB = "e-formal-20261208-01"


def tail(path, limit=12, byte_limit=128 * 1024):
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            size = stream.tell()
            offset = max(0, size - byte_limit)
            stream.seek(offset)
            lines = stream.read(size - offset).splitlines(keepends=True)
        if offset and lines:
            lines = lines[1:]
        complete = [line for line in lines if line.endswith(b"\n")]
        return {"file": str(path), "bytes_at_capture": size, "read_offset": offset,
                "raw_complete_lines": [line.decode("utf-8", errors="replace").rstrip("\n")
                                       for line in complete[-limit:]]}
    except FileNotFoundError:
        return None


def state_at(job_dir):
    status = read(job_dir / "status.json", {})
    result = {name: status[name] for name in (
        "status", "started_at", "received_at", "ended_at", "exit_code", "job_id", "error",
        "result_path", "supervisor", "worker",
    ) if name in status}
    for key in ("supervisor", "worker"):
        if not status.get(key):
            continue
        expected = status[key]
        try:
            actual = proc_identity(expected["pid"])
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            actual = None
        result[key + "_proc_readback"] = actual
    return result


def e_evaluation():
    root = Path(JOB_ROOT, E_JOB)
    evaluation = root / "output" / "llama" / "evaluation"
    rows = {}
    for condition in CONDITIONS:
        out = evaluation / condition
        metrics = read(out / "metrics.json")
        predictions = tail(out / "predictions.jsonl", 1)
        index = None
        if predictions and predictions["raw_complete_lines"]:
            index = json.loads(predictions["raw_complete_lines"][-1])["row_idx"]
        rows[condition] = {
            "completed_metric": metrics,
            "file": str(out / "predictions.jsonl"),
            "last_complete_row_index": index,
            "rows_from_contiguous_index": index + 1 if index is not None else 0,
            "bytes_at_capture": predictions["bytes_at_capture"] if predictions else 0,
        }
    return {"runner": state_at(root), "conditions": rows}


def worker_record(path):
    metadata = {}
    for name in ("progress.json", "status.json", "result.json", "failure.json", "first-update-audit.json",
                 "resume.json", "phase_request.json", "phase_admit.json", "selected.json",
                 "pipeline.json"):
        value = read(path / name)
        if value is not None:
            metadata[name] = value
    logs = []
    for file in [path / "worker.log", path / "updates.jsonl", *sorted(path.glob("stages/*/updates.jsonl")),
                 *sorted(path.glob("stages/*/worker.log"))]:
        sample = tail(file, 20 if file.suffix == ".jsonl" else 10)
        if sample is not None:
            logs.append(sample)
    checkpoints = [{"path": str(file), "bytes": file.stat().st_size, "mtime": file.stat().st_mtime}
                   for file in sorted([*path.glob("*.pt"), *path.glob("stages/*/*.pt")])]
    validation = [{"file": str(file), "contents": read(file)}
                  for file in sorted([*path.glob("validation-*/validation.json"),
                                      *path.glob("stages/validation-*/receipt.json")])]
    prediction_progress = {}
    stage = metadata.get("status.json", {})
    if stage.get("phase") == "evaluation" and stage.get("stage_dir"):
        prediction = Path(stage["stage_dir"]) / "native" / stage["condition"] / "predictions.jsonl"
        sample = tail(prediction, 1)
        if sample and sample["raw_complete_lines"]:
            index = json.loads(sample["raw_complete_lines"][-1])["row_idx"]
            prediction_progress[stage["condition"]] = {"users": index + 1, "sample": sample}
    return {"metadata": metadata, "logs": logs, "checkpoint_stat": checkpoints,
            "validation": validation, "prediction_progress": prediction_progress}


def observe(job_id, *, active_only=False):
    started = utc()
    job_dir = Path(JOB_ROOT, job_id)
    queue = read(CAMPAIGN / "queue.json")
    active = {}
    if queue and queue["job_id"] == job_id:
        for name, item in queue["jobs"].items():
            if (item["state"] in {"ACTIVE", "FAILED", "RETRY"}
                    or (item["state"] == "COMPLETE" and (not active_only or name.startswith("llama-")))):
                active[name] = worker_record(Path(item["attempts"][-1]["path"]))
    fresh_gpus = gpu_snapshot()
    locks = subprocess.check_output(["lslocks", "--noheadings", "--output", "PID,TYPE,MODE,PATH"],
                                    text=True, timeout=5)
    return {
        "job_id": job_id, "started_capture_at": started, "ended_capture_at": utc(),
        "runner": state_at(job_dir), "accepted": read(job_dir / "accepted.json"),
        "scope": ("Queue, atomic JSON worker records, last complete lines of append-only worker logs; "
                  "checkpoint stat without reading tensor payloads; reads are timestamped and non-atomic."),
        "queue": queue, "fresh_gpus": fresh_gpus, "e_original": e_evaluation(),
        "canonical_locks": [line.strip() for line in locks.splitlines()
                            if "/data/bwwu/experiment-e-prep/GPU-" in line],
        "worker_evidence": active, "preflight_log": tail(CAMPAIGN / "preflight" / "worker.log"),
        "latest_events": tail(CAMPAIGN / "events.jsonl", 25),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("--active-only", action="store_true",
                        help="omit detailed completed GRID observations, retaining all queue states")
    args = parser.parse_args()
    if not re.fullmatch(r"ipa-formal-[a-z0-9-]+", args.job):
        parser.error("invalid formal campaign job ID")
    print(json.dumps(observe(args.job, active_only=args.active_only), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
