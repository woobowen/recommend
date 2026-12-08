"""Read live E stage state and export bounded evidence from the runner job directory."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tarfile
import time


def read_json(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None


def records(path):
    with path.open("rb") as stream:
        for line in stream:
            if line.endswith(b"\n"):
                yield json.loads(line)


def last_record(path):
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        count = min(size, 65536)
        stream.seek(size - count)
        lines = stream.read().split(b"\n")
    if len(lines) >= 2 and (len(lines) >= 3 or count == size):
        return json.loads(lines[-2])
    return None


def observation(job):
    output = job / "output"
    job_state = read_json(job / "status.json")
    data = {"observed_unix": time.time(),
            "job_state": job_state, "attempt": read_json(job / "attempt.json"),
            "joint": read_json(output / "joint.json"),
            "gpu": last_record(output / "gpu.jsonl")}
    for name in ("grid", "llama"):
        root = output / name
        starts = [entry for item in sorted(root.glob("train*/training_started.json"))
                  if (entry := read_json(item)) is not None]
        updates = [entry for item in sorted(root.glob("train*/updates.jsonl")) for entry in records(item)]
        counts = {metric: sum(item[metric] for item in updates)
                  for metric in ("groups", "hit", "any", "mixed", "zero", "one", "invalid", "duplicates")}
        metrics = [{"stage": str(file.parent), "metrics": read_json(file)}
                   for file in sorted(root.glob("**/validation-*/metrics.json"))]
        metrics.extend({"stage": str(file.parent), "metrics": read_json(file)}
                       for file in sorted(root.glob("validation-*/summary.json")))
        status = read_json(root / "status.json")
        stage_path = status.get("stage_path") if status else None
        data[name] = {"status": status, "training_starts": starts,
                      "worker_phase": read_json(Path(stage_path) / "worker_phase.json") if stage_path else None,
                      "first_update": updates[0] if updates else None, "last_update": updates[-1] if updates else None,
                      "updates": len(updates), "counts": counts,
                      "finite_gradient_and_loss": all(
                          all(abs(item[k]) < float("inf") for k in
                              ("total_loss", "gradient_norm_preclip", "actor", "gold", "kl"))
                          for item in updates) if updates else None,
                      "validation_results": metrics, "selected": read_json(root / "selected.json")}
    return data


def export(job, destination):
    manifest = {"job": job.name, "export_start_unix": time.time(), "files": {}}
    with tarfile.open(destination, "x:gz", compresslevel=6) as bundle:
        for path in sorted(job.rglob("*")):
            if path.is_symlink() or not path.is_file() or path.suffix in {".pt", ".tmp"}:
                continue
            name = str(path.relative_to(job))
            if any(part.startswith(".") for part in path.relative_to(job).parts):
                continue
            try:
                with path.open("rb") as stream:
                    initial = os.fstat(stream.fileno())
                    if not stat.S_ISREG(initial.st_mode):
                        continue
                    captured_at = time.time()
                    content = stream.read(initial.st_size)
            except FileNotFoundError:
                continue
            partial = 0
            if path.suffix == ".jsonl" and content and not content.endswith(b"\n"):
                last = content.rfind(b"\n") + 1
                partial = len(content) - last
                content = content[:last]
            record = {"sampled_unix": captured_at, "source_bytes_at_open": initial.st_size,
                      "sha256": hashlib.sha256(content).hexdigest(),
                      "included_bytes": len(content), "excluded_incomplete_jsonl_bytes": partial}
            entry = tarfile.TarInfo(name)
            entry.size, entry.mtime = len(content), int(initial.st_mtime)
            bundle.addfile(entry, io.BytesIO(content))
            manifest["files"][name] = record
        manifest["export_end_unix"] = time.time()
        manifest["boundary"] = "Per-file length at open; only complete JSONL lines; no atomic directory claim."
        content = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
        entry = tarfile.TarInfo("evidence-export-manifest.json")
        entry.size = len(content)
        bundle.addfile(entry, io.BytesIO(content))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        export(args.job, args.export)
    else:
        print(json.dumps(observation(args.job), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
