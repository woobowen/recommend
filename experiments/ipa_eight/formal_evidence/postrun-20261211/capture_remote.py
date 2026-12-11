"""Read-only IPA campaign snapshot. Run via Windows OpenSSH: python3 -B - < this_file."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

CAMPAIGN = Path("/data/bwwu/ipa-eight-20261209/formal-runs/ipa-72-grid-1-pu-20261210")
JOB_ROOT = Path("/home/bwwu/grid-audits/sid-extensions-p0/jobs")
IPA = JOB_ROOT / "ipa-formal-20261210-01"
E = JOB_ROOT / "e-formal-20261208-01"
CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")


def now():
    return datetime.now(timezone.utc).isoformat()


def run(*argv):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=8)
    return {"argv": argv, "returncode": result.returncode, "stdout": result.stdout,
            "stderr": result.stderr}


def read(path):
    try:
        with path.open("rb") as file:
            info = os.fstat(file.fileno())
            body = file.read(info.st_size)
    except FileNotFoundError:
        return None, None
    return body, info


def last_lines(path, count):
    try:
        with path.open("rb") as file:
            size = os.fstat(file.fileno()).st_size
            start = max(0, size - 131072)
            file.seek(start)
            lines = file.read(size - start).splitlines(keepends=True)
    except FileNotFoundError:
        return None
    if start:
        lines = lines[1:]
    complete = [line.decode("utf-8") for line in lines if line.endswith(b"\n")][-count:]
    return {"source": str(path), "bytes_at_capture": size, "read_start": start, "lines": complete}


def prediction_progress(path, next_index):
    tail = last_lines(path, 1)
    if tail is None:
        return None
    row = json.loads(tail["lines"][-1]) if tail["lines"] else None
    value = row.get(next_index) if row is not None else None
    return {k: v for k, v in tail.items() if k != "lines"} | {
        "last_row_index": value,
        "users_from_row_index": value + 1 if value is not None else None,
        "last_row_fields": sorted(row) if row is not None else [],
    }


def capture(tar):
    files = {}

    def add(name, body):
        info = tarfile.TarInfo(name)
        info.size = len(body)
        tar.addfile(info, BytesIO(body))

    def raw(path, name, limit=None, full_lines=False):
        contents, info = read(path)
        if contents is None:
            return None
        if full_lines and not contents.endswith(b"\n"):
            contents = contents[:contents.rfind(b"\n") + 1]
        if limit is not None:
            contents = contents[-limit:]
        add(name, contents)
        files[name] = {
            "source": str(path), "bytes_at_capture": info.st_size, "mtime_ns": info.st_mtime_ns,
            "bytes_captured": len(contents), "sha256": sha256(contents).hexdigest(),
        }
        return contents

    def manifest_json(name, contents):
        add(name, json.dumps(contents, ensure_ascii=False, indent=2).encode() + b"\n")

    def package_runtime(root, name):
        for filename in ("request.json", "accepted.json", "attempt.json"):
            if name == "ipa":
                raw(root / filename, "runner/" + filename)
        status = json.loads((root / "status.json").read_bytes())
        keys = ("job_id", "status", "received_at", "started_at", "ended_at", "exit_code",
                "supervisor", "worker", "worker_may_be_live", "result_path")
        return {k: status[k] for k in keys if k in status}

    start = now()
    clock_offset = (time.time_ns() - time.monotonic_ns()) / 1e9
    queue = json.loads(raw(CAMPAIGN / "queue.json", "queue.json"))
    matrix = json.loads(raw(CAMPAIGN / "matrix.json", "matrix.json"))
    if queue["job_id"] != IPA.name or len(matrix["jobs"]) != 73:
        raise RuntimeError("Unexpected campaign")
    gpu_time = now()
    gpu = run("nvidia-smi", "--query-gpu=index,uuid,name,temperature.gpu,power.draw,memory.total,"
              "memory.used,memory.free,utilization.gpu", "--format=csv")
    gpu_apps = run("nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv")
    locks = run("lslocks", "--noheadings", "--output", "PID,TYPE,MODE,PATH")
    locks["stdout"] = "\n".join(line for line in locks["stdout"].splitlines()
                               if "/data/bwwu/experiment-e-prep/GPU-" in line or str(CAMPAIGN) in line)
    own_pids = [str(p["pid"]) for v in (queue["resources"].get("workers") or {}).values()
                for p in (v.get("process"), (v.get("progress") or {}))
                if p and "pid" in p]
    own_pids += [str(queue["coordinator"]["pid"])]
    processes = run("ps", "-p", ",".join(dict.fromkeys(own_pids)), "-o", "pid,ppid,pgid,sid,stat,lstart,etime,args")
    disk = run("df", "-B1", str(CAMPAIGN))
    raw(CAMPAIGN / "events.jsonl", "events.jsonl", full_lines=True)
    raw(CAMPAIGN / "resources.jsonl", "resources.jsonl", full_lines=True)
    raw(CAMPAIGN / "gpu0-grid-share.json", "gpu0-grid-share.json")
    runtime = package_runtime(IPA, "ipa")
    e_runtime = package_runtime(E, "e")
    release = Path("/data/bwwu/ipa-eight-20261209/releases") / queue["commit"]
    physical_release = release.resolve(strict=True)
    archive = release / "formal-source.tar"
    runner_path = Path(runtime["supervisor"]["argv"][4])
    source_integrity = run("sha256sum", "--quiet", "-c", str(release / "SOURCE.sha256")) if Path.cwd() == physical_release else None
    if source_integrity is None:
        check = subprocess.run(["sha256sum", "--quiet", "-c", "SOURCE.sha256"], cwd=physical_release,
                               capture_output=True, text=True, timeout=10)
        source_integrity = {"argv": check.args, "returncode": check.returncode,
                            "stdout": check.stdout, "stderr": check.stderr}
    hashes = run("sha256sum", str(archive), str(runner_path), str(runner_path) + ".deployment.json")
    raw(release / "SOURCE.sha256", "source/SOURCE.sha256")
    raw(archive, "source/formal-source.tar")
    request_names = sorted(p.name for p in release.parents[1].joinpath("requests").glob("*ipa*"))
    ipa_runner_names = sorted(p.name for p in JOB_ROOT.iterdir() if p.name.startswith("ipa-"))
    qu_named = [str(p.relative_to(CAMPAIGN)) for p in (CAMPAIGN / "jobs").glob("llama*-qu")]
    e_test_metrics = {condition: json.loads((E / "output/llama/evaluation" / condition /
                                               "metrics.json").read_bytes()) for condition in CONDITIONS}
    attempts = {}
    for spec in matrix["jobs"]:
        name = spec["id"]
        item = queue["jobs"][name]
        for entry in item["attempts"]:
            path = Path(entry["path"])
            if path.parent.parent != CAMPAIGN / "jobs" or path.parent.name != name:
                raise RuntimeError(f"Unexpected attempt path: {path}")
            prefix = str(path.relative_to(CAMPAIGN))
            if spec["family"] == "grid":
                paths = [
                    *(path / f for f in ("job.json", "progress.json", "result.json", "failure.json",
                                         "pause.request", "resume.json", "effective.json", "route_audit.json",
                                         "identity.json")),
                    *path.glob("validation-*/validation.json"),
                    *path.glob("test-*/**/result.json"),
                    *path.glob("*.updates.jsonl"),
                    path / "updates.jsonl", path / "step_starts.jsonl",
                ]
            else:
                paths = [
                    *(path / f for f in ("job.json", "status.json", "selected.json", "result.json", "failure.json",
                                        "phase_request.json", "phase_admit.json", "effective.json",
                                        "pipeline.json")),
                    *path.glob("selection-*.json"), *path.glob("stages/*/*.json"),
                    *path.glob("stages/*/native/*/metrics.json"),
                    *path.glob("stages/*/updates.jsonl"), *path.glob("stages/*/step_starts.jsonl"),
                    *path.glob("stages/*/worker.log"),
                ]
            for file in sorted(set(paths)):
                raw(file, str(file.relative_to(CAMPAIGN)), full_lines=file.suffix == ".jsonl")
            if item["state"] in ("ACTIVE", "RETRY"):
                paths_by_split = (list(path.glob("test-*/*/*.jsonl")) if spec["family"] == "grid"
                                  else list(path.glob("stages/evaluation-*/native/*/predictions.jsonl")))
                attempts[prefix] = {
                    "log_tail": last_lines(path / "worker.log", 30),
                    "test_prediction_progress": {
                        str(file.relative_to(path)): prediction_progress(file, "row_idx")
                        for file in sorted(paths_by_split)
                    },
                }
    timings = {"capture_started_at": start, "capture_finished_at": now(), "gpu_snapshot_at": gpu_time,
               "campaign": str(CAMPAIGN), "release": str(release), "physical_release": str(physical_release),
               "clock_offset_seconds": clock_offset,
               "ipa_runner": runtime, "e_runner": e_runtime, "gpu": gpu, "gpu_apps": gpu_apps,
               "locks": locks, "processes": processes, "disk": disk,
               "source_integrity": source_integrity, "source_archive_and_runner_hashes": hashes,
               "registered_ipa_jobs": ipa_runner_names, "existing_ipa_requests": request_names,
               "qu_llama_named_workers": qu_named, "e_eval_prior": e_test_metrics, "live_attempts": attempts}
    manifest_json("capture.json", timings)
    manifest_json("files.json", files)


with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz", compresslevel=2) as archive:
    capture(archive)
