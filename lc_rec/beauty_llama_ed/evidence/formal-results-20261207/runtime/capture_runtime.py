"""Read terminal formal run evidence and emit one tar.gz to stdout. No GPU or server writes."""
import hashlib
import io
import json
import os
from datetime import datetime
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
from zoneinfo import ZoneInfo

SERVER_ROOT = Path("/data/bwwu/lc-rec/beauty-llama-ed-20261203")
OUTPUT = SERVER_ROOT / "formal-20261204"
COMMIT = "00693c7b793a5f2e6528159efe1617155bc36e50"
SOURCE = SERVER_ROOT / "releases" / COMMIT
JOBS = Path("/home/bwwu/grid-audits/sid-extensions-p0/jobs")
JOB_PREFIX = "letter-beauty-v2-ed-formal-20261204-formal-"


def load(path):
    return json.loads(path.read_bytes())


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(*argv, cwd=None):
    return subprocess.check_output(argv, cwd=cwd, text=True)


def put_json(archive, name, value):
    raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    info = tarfile.TarInfo(name)
    info.mode = 0o600
    info.size = len(raw)
    archive.addfile(info, io.BytesIO(raw))


def selected_cpu_check(selection, attempt):
    # No CUDA visibility and an explicit CPU load. The sole input is the trusted formal checkpoint.
    import torch

    torch.set_num_threads(1)
    selected_path = OUTPUT / "training" / selection["selected_file"]
    actual_sha = hash_file(selected_path)
    assert actual_sha == selection["selected_sha256"]
    payload = torch.load(selected_path, map_location="cpu", weights_only=True, mmap=True)
    assert set(payload) == {"binding", "selection", "trainable"}
    assert payload["binding"] == selection["binding"] and payload["selection"] == selection["best"]
    train = load(OUTPUT / "training/attempt-1/effective.json")["model"]["parameters"]
    expected = {name: record for name, record in train.items() if record["trainable"]}
    assert expected.keys() == payload["trainable"].keys() == attempt["strict_trainable_sha256"].keys()
    assert expected.keys() == {name for name, record in attempt["model"]["parameters"].items() if record["trainable"]}
    values = {}
    for name, tensor in payload["trainable"].items():
        actual = dict(shape=list(tensor.shape), dtype=str(tensor.dtype), trainable=True)
        assert actual == expected[name] == attempt["model"]["parameters"][name] and tensor.device.type == "cpu"
        array = tensor.detach().contiguous().view(torch.uint8).numpy()
        values[name] = hashlib.sha256(memoryview(array)).hexdigest()
    assert values == attempt["strict_trainable_sha256"]
    return {"path": str(selected_path), "bytes": selected_path.stat().st_size, "sha256": actual_sha,
            "torch": torch.__version__, "device": "cpu", "weights_only": True, "mmap": True,
            "binding_equal": True, "selection_equal": True, "strict_trainable_count": len(values),
            "strict_trainable_sha256_match": True, "checked_keys_shapes_dtypes": True}


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    query = json.loads(run("/usr/bin/python3", "-B", "-m", "lc_rec.beauty_llama_ed.chain", "query",
                           "--output", str(OUTPUT), cwd=SOURCE))
    assert query["status"] == "SUCCEEDED" and not query["controller_active"]
    space = os.statvfs(OUTPUT)
    checkpoints = sorted((OUTPUT / "training").glob("*.pt"))
    gpu = run("nvidia-smi", "--query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,utilization.gpu", "--format=csv")
    compute = run("nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv")
    job_names = sorted(path.name for path in JOBS.glob(JOB_PREFIX + "*"))
    assert set(job_names) == {JOB_PREFIX + phase + "-r1" for phase in ("train", "evaluation")}
    snapshot = {"time_local": datetime.now(ZoneInfo("America/New_York")).isoformat(), "host": socket.gethostname(),
                "data_filesystem_free_bytes": space.f_bavail * space.f_frsize,
                "data_filesystem_total_bytes": space.f_blocks * space.f_frsize,
                "disk_allocated_bytes": run("du", "-B1", "-d", "1", str(OUTPUT)),
                "disk_files_logical_bytes": run("du", "--apparent-size", "-B1", "-d", "1", str(OUTPUT)),
                "checkpoint_sizes_bytes": {p.name: p.stat().st_size for p in checkpoints},
                "gpu_snapshot_csv": gpu, "compute_snapshot_csv": compute, "formal_runner_dirs": job_names}
    sha_check = run("sha256sum", "-c", "SOURCE.sha256", cwd=SOURCE)
    envelope = load(OUTPUT / "complete.json")
    envelopes = {label: path for label, path in (
        ("train", "training/complete.json"), ("generation", "generation/final/completion.json"),
        ("metrics", "metrics/completion.json"), ("comparison", "comparison/completion.json"))}
    actual = {label: hash_file(OUTPUT / path) for label, path in envelopes.items()}
    assert envelope["source_commit"] == COMMIT and envelope["status"] == "COMPLETE"
    assert envelope["job_id"] == JOB_PREFIX + "evaluation-r1"
    assert all(envelope[label] == value for label, value in actual.items())
    assert hash_file(SOURCE / "SOURCE.sha256") == load(OUTPUT / "chain/plan.json")["source_manifest_sha256"]
    training = load(OUTPUT / "training/complete.json")
    attempt_path, = (OUTPUT / "generation/attempts").glob("*/attempt.json")
    attempt = load(attempt_path)
    assert attempt["resumed_after_chunks"] == 0 and attempt["committed"] == 699
    checkpoint = selected_cpu_check(training, attempt)
    timings = attempt.pop("timing")
    projection = {"source": str(attempt_path), "source_bytes": attempt_path.stat().st_size,
                  "source_sha256": hash_file(attempt_path), "omitted_field": "timing",
                  "timing_rows_per_condition": {name: len(rows) for name, rows in timings.items()},
                  "record": attempt}
    files = ["complete.json", "chain/plan.json", "chain/status.json", "chain/controller.log",
             "chain/train-r1.resources.json", "chain/evaluation-r1.resources.json",
             "training/attempt-1/effective.json", *envelopes.values(),
             "generation/generation-runtime.json", "pipeline-train-attempt-1/train.json",
             "pipeline-evaluation-attempt-1/generate.json", "pipeline-evaluation-attempt-1/independent_metrics.json",
             "pipeline-evaluation-attempt-1/comparisons.json"]
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        for rel in files:
            archive.add(OUTPUT / rel, arcname=f"output/{rel}", recursive=False)
        for stage in ("train", "evaluation"):
            name = JOB_PREFIX + stage + "-r1"
            archive.add(OUTPUT / (name + ".json"), arcname=f"output/{name}.json", recursive=False)
            for member in ("request.json", "accepted.json", "attempt.json", "status.json", "cleanup.json", "work.log", "supervisor.log"):
                archive.add(JOBS / name / member, arcname=f"runner/{stage}/{member}", recursive=False)
        archive.add(SOURCE / "SOURCE.sha256", arcname="frozen/SOURCE.sha256", recursive=False)
        for rel in ("config.json", "formal_limits.json", "numerical_policy.json"):
            archive.add(SOURCE / "lc_rec/beauty_llama_ed" / rel, arcname=f"frozen/{rel}", recursive=False)
        put_json(archive, "checks/query.json", query)
        put_json(archive, "checks/resources.json", snapshot)
        put_json(archive, "checks/generation-attempt-projection.json", projection)
        put_json(archive, "checks/checkpoint-and-completion.json", {"checkpoint": checkpoint, "receipt_sha256": actual,
                                                                    "source_check_stdout": sha_check})


if __name__ == "__main__":
    main()
