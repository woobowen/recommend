#!/usr/bin/env python3
"""Read E artifacts on new-server. Stream stdout in binary mode to local files."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

JOB = Path("/home/bwwu/grid-audits/sid-extensions-p0/jobs/e-formal-20261208-01")
OUT = JOB / "output/llama"
CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")
BOUNDARIES = range(64, 385, 64)


def capture_predictions():
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", compresslevel=4, mtime=0) as stream:
        for name, path in (
            *((f"test/{c}", OUT / "evaluation" / c / "predictions.jsonl") for c in CONDITIONS),
            *((f"validation/{s:06d}", OUT / f"validation-{s:06d}/Normal/predictions.jsonl") for s in BOUNDARIES),
        ):
            digest = hashlib.sha256()
            size = 0
            rows = 0
            with path.open("rb") as source:
                for line in source:
                    digest.update(line)
                    size += len(line)
                    row = json.loads(line)
                    candidates = row["candidates"]
                    # Preserve the entire decoded field while writing its repeated prompt once.
                    prefix = candidates[0]["raw_decoded"].rsplit("Response:", 1)[0]
                    for candidate in candidates:
                        original = candidate.pop("raw_decoded")
                        if not original.startswith(prefix):
                            raise ValueError(f"{path}: inconsistent decoded prompt at row {rows}")
                        candidate["decoded_tail"] = original[len(prefix):]
                    row["decoded_prefix"] = prefix
                    stream.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False,
                                            allow_nan=False).encode() + b"\n")
                    rows += 1
            stream.write(json.dumps({"end_of_stream": name, "source": str(path), "rows": rows,
                                     "original_bytes": size, "original_sha256": digest.hexdigest()},
                                    separators=(",", ":")).encode() + b"\n")


def add_object(archive, name, value):
    blob = (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()
    info = tarfile.TarInfo(name)
    info.size = len(blob)
    archive.addfile(info, io.BytesIO(blob))


def capture_receipts():
    request = json.loads((JOB / "request.json").read_bytes())
    release = Path(request["cwd"])
    assets = json.loads((release / "llama_assets.json").read_bytes())
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz", compresslevel=4) as archive:
        for name in ("accepted.json", "attempt.json", "status.json", "cleanup.json", "request.json",
                     "supervisor.log", "work.log", "output/joint.json", "output/joint-completed.json",
                     "output/joint-preflight.json"):
            archive.add(JOB / name, arcname=name, recursive=False)
        for path in sorted(OUT.rglob("*")):
            if path.is_file() and path.suffix in {".json", ".jsonl", ".log"} and path.name != "predictions.jsonl":
                archive.add(path, arcname=path.relative_to(JOB).as_posix(), recursive=False)
        for kind in ("index", "inter"):
            path = Path(assets["data_root"]) / "Instruments" / f"Instruments.{kind}.json"
            archive.add(path, arcname=f"inputs/{path.name}", recursive=False)
        path = Path(assets["adapter"]) / "added_tokens.json"
        archive.add(path, arcname="inputs/added_tokens.json", recursive=False)
        records = []
        for item in request["inputs"]:
            file = Path(item["path"])
            if file.parent == release and file.suffix in {".py", ".json"} or (
                file.is_relative_to(release / "llama_native") and file.suffix in {".py", ".json"}
            ):
                result = hashlib.sha256(file.read_bytes()).hexdigest()
                if result != item["sha256"]:
                    raise ValueError(f"{file}: launch hash mismatch")
                name = file.relative_to(release).as_posix()
                if not name.startswith(("grid", "verify_grid", "acquire_grid")):
                    archive.add(file, arcname=f"frozen-source/{name}", recursive=False)
                    records.append({"frozen_path": name, "server_path": str(file), "sha256": result})
        add_object(archive, "frozen-source/server-request-readback.json", records)
        stat = {str(path.relative_to(JOB)): {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                for path in sorted(OUT.glob("train-*/last.pt"))}
        add_object(archive, "checkpoint-stat.json", stat)


if __name__ == "__main__":
    {"predictions": capture_predictions, "receipts": capture_receipts}[sys.argv[1]]()
