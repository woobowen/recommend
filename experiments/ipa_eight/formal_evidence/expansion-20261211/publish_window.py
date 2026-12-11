"""Publish the evidence needed for review, with the source path of each raw file."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

PU = "llama-letter-instruments-a0-42-pu"
QU = "llama-letter-instruments-a0-42-qu"


def included(name, resumed_grid):
    parts = PurePosixPath(name).parts
    if parts[0] in {"campaign", "cutover", "runner", "releases"}:
        return True
    if parts[0] != "attempts":
        return False
    _, cell, attempt, *artifact = parts
    if cell == QU:
        return True
    if cell == PU:
        if attempt == "attempt-001" and len(artifact) > 1:
            return artifact[1] == "train-000384" or (
                artifact[1].startswith("validation-") and artifact[-1] == "receipt.json"
            )
        if attempt != "attempt-001" and "predictions.jsonl" in artifact:
            return False
        return True
    if cell in resumed_grid:
        return True
    return artifact[-1] in {"result.json", "resume.json", "progress.json", "job.json"}


def publish(raw, output):
    source = json.loads((raw / "files.json").read_bytes())
    resume = set(json.loads((raw / "cutover/drained.json").read_bytes())) - {PU}
    output.mkdir(parents=False, exist_ok=False)
    retained = {}
    for name, entry in source["files"].items():
        if not included(name, resume):
            continue
        path = raw / name
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Source evidence does not match manifest: {name}")
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        retained[name] = entry
    source["files"] = retained
    source["scope"] += (
        " Published selection includes the full sampled timeline, handoff and runner, "
        "new QU and original PU boundary evidence, inherited GRID resume data, and other GRID status/results."
    )
    (output / "files.json").write_text(json.dumps(source, indent=2) + "\n")
    print(json.dumps({"published_members": len(retained) + 1,
                      "published_raw_bytes": sum(item["bytes_copied"] for item in retained.values())}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("published", type=Path)
    args = parser.parse_args()
    publish(args.raw, args.published)
