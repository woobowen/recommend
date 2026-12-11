"""One mocked formal worker. No NVIDIA/Torch/model calls."""
import json
import os
from pathlib import Path
import sys
import time
import uuid

out = Path(sys.argv[1])
job = json.loads((out / "job.json").read_text())
name = job["id"]


def emit(path, value):
    new = path.with_suffix(".new")
    new.write_text(json.dumps(value))
    new.replace(path)


def until(predicate):
    while not predicate():
        if (out / "fixture-abort").exists():
            raise SystemExit(42)
        time.sleep(.01)


def phase(kind, step):
    token = uuid.uuid4().hex
    gate = out / "phase_request.json"
    ack_path = out / "phase_admit.json"
    request = {
        "job_id": name, "phase": kind, "step": step, "condition": None,
        "token": token, "min_free_mib": {"train": 20500, "validation": 22700}[kind],
        "requested_unix": time.time(), "config_sha256": "fixture",
    }
    emit(out / "status.json", dict(request, status="WAITING_PHASE"))
    emit(gate, request)
    until(lambda: ack_path.exists() and json.loads(ack_path.read_text())["token"] == token)
    ack = json.loads(ack_path.read_text())
    assert ack["gpu_uuid"] == os.environ["CUDA_VISIBLE_DEVICES"]
    assert ack["free_mib"] >= request["min_free_mib"]
    stage = out / "stages" / f"{kind}-{step:06d}"
    stage.mkdir(parents=True)
    running = dict(request, pid=os.getpid(), status="RUNNING_PHASE", started_unix=time.time(),
                   stage_dir=str(stage), gpu=ack["gpu_uuid"])
    emit(stage / "launch.json", running)
    emit(out / "status.json", running)
    if kind == "validation":
        prediction = stage / "native" / "Normal" / "predictions.jsonl"
        prediction.parent.mkdir(parents=True)
        prediction.write_text("fixture BF16 stability witness\n")
    until(lambda: (out / f"fixture-finish-{kind}").exists())
    gate.unlink()


if job["family"] == "grid":
    emit(out / "progress.json", {"id": name, "step": 123, "phase": "training"})
    until(lambda: (out / "pause.request").exists())
    checkpoint = out / "last.pt"
    checkpoint.write_text("fake checkpoint from optimizer step 123")
    emit(out / "result.json", {"id": name, "status": "PAUSED", "step": 123,
                               "checkpoint": str(checkpoint)})
    raise SystemExit(0)

phase("train", 64)
until(lambda: (out / "fixture-request-validation").exists())
phase("validation", 64)
if (out / "fixture-malformed").exists():
    emit(out / "result.json", {"id": name, "status": "COMPLETE", "updates": 384,
                               "training_windows": 1536, "selected": {"validations": [{}]}})
    raise SystemExit(0)
if (out / "fixture-failure").exists():
    raise SystemExit(41)
checks = []
for step in range(64, 385, 64):
    checkpoint = out / f"checkpoint-{step}.fixture"
    checkpoint.write_text(f"fixture {step}\n")
    checks.append({"checkpoint": {"step": step, "file": str(checkpoint), "bytes": checkpoint.stat().st_size},
                   "score": .1})
test = {}
for condition in ("Normal", "S2", "S3a", "S3b", "S4"):
    predictions = out / f"{condition}.jsonl"
    predictions.write_text("fixture prediction\n")
    test[condition] = {"metrics": {condition: {"users": 24772, "candidates": 495440}},
                       "predictions": str(predictions)}
emit(out / "result.json", {
    "id": name, "status": "COMPLETE", "source_commit": job["source_commit"], "method": job["method"],
    "updates": 384, "training_windows": 1536,
    "selected": {"last": checks[-1]["checkpoint"], "validations": checks, "best": {**checks[0]["checkpoint"], "score": .1}},
    "test": test,
})
