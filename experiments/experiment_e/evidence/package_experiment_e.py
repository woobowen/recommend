"""Build and verify one lossless review ZIP of the published Experiment E tree."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import zipfile


BASE = "experiments/experiment_e"
PREFIX = "Experiment_E"
SECRET = re.compile(
    rb"(?i)(github_pat_[a-z0-9_]{20,}|gh[opsu]_[a-z0-9]{30,}|"
    rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|Authorization:\s*(Bearer|Basic)\s+[a-z0-9_-]{20,}|"
    rb"X-Amz-Signature=[0-9a-f]{20,})")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("git_root", type=Path)
    parser.add_argument("publication", help="full Git commit")
    parser.add_argument("readback", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    data = subprocess.check_output(
        ["git", "-C", str(args.git_root), "archive", args.publication, BASE])
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for entry in tar.getmembers():
            if entry.isdir():
                continue
            path = Path(entry.name)
            if not entry.isfile() or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"unexpected source entry {entry.name}")
            relative = str(path.relative_to(BASE))
            content = tar.extractfile(entry).read()
            if relative in files or SECRET.search(content):
                raise ValueError(f"duplicate or sensitive member {relative}")
            files[relative] = content
    readback = args.readback.read_bytes()
    if SECRET.search(readback):
        raise ValueError("sensitive readback")
    files["PUBLICATION_READBACK.json"] = readback
    required = {
        "README.md", "RESULTS.md", "grid_route.py", "llama_route.py", "train.py", "objective.py",
        "grid_assets.json", "llama_assets.json", "reload_check.py", "run_job.py", "server.py",
        "grid.json", "llama.json", "check_objective.py", "summarize.py",
        "evidence/independent-review.md", "evidence/grid-r2/output/train-0/updates.jsonl",
        "evidence/llama-r2/output/train-0/updates.jsonl", "evidence/grid-r2/output/evaluation/summary.json",
        "evidence/llama-r2/output/evaluation/summary.json", "evidence/reused-runner.py",
        "evidence/check-objective.json",
    }
    capacities = ("grid-solo-capacity", "grid-pair-capacity", "mixed-capacity")
    for job in capacities:
        required.update({f"evidence/{job}/query.json", f"evidence/{job}/output/gpu.jsonl",
                         f"evidence/{job}/output/train-0/updates.jsonl"})
    required.update({"evidence/source-diffs/new-e-against-base.patch",
                     "evidence/grid-pair-capacity/output/train-1/updates.jsonl",
                     "evidence/mixed-capacity/output/train-grid/updates.jsonl"})
    missing = required - files.keys()
    if missing:
        raise ValueError(f"unavailable review requirements {sorted(missing)}")
    index = {name: {"sha256": sha(blob), "bytes": len(blob)} for name, blob in sorted(files.items())}
    files["MEMBERS.json"] = (json.dumps(index, indent=2, ensure_ascii=False) + "\n").encode()
    temporary = args.output.with_suffix(".zip.partial")
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, blob in sorted(files.items()):
            archive.writestr(f"{PREFIX}/{name}", blob)
    with zipfile.ZipFile(temporary, "r") as archive, tempfile.TemporaryDirectory(prefix="e-audit-check-") as tmp:
        assert archive.testzip() is None
        names = archive.namelist()
        assert len(names) == len(set(names)) == len(files)
        assert all(name.startswith(PREFIX + "/") and ".." not in Path(name).parts for name in names)
        archive.extractall(tmp)
        for name, blob in files.items():
            extracted = Path(tmp) / PREFIX / name
            if extracted.stat().st_size != len(blob) or sha(extracted.read_bytes()) != sha(blob):
                raise ValueError(f"extraction verification failed {name}")
        argv = ["python3", "-B", str(Path(tmp) / PREFIX / "summarize.py")]
        replay_jobs = ("grid-r2", "llama-r2", *capacities)
        jobs = [str(Path(tmp) / PREFIX / "evidence" / job) for job in replay_jobs]
        replay = json.loads(subprocess.check_output([*argv, *jobs]))
        assert all(item["status"] == "SUCCEEDED" for item in replay)
        assert all(item["evaluation"]["per_user_metrics_recomputed"] for item in replay[:2])
        for item in replay[2:]:
            assert all(worker["complete_updates"] == 3 for worker in item["training"].values())
        for item in replay[3:]:
            assert item["sampled_both_resident_count"] > 0 and len(item["overlapping_training_updates"]) >= 3
    if args.output.exists():
        raise FileExistsError(args.output)
    temporary.rename(args.output)
    receipt = {
        "zip": str(args.output.resolve()), "bytes": args.output.stat().st_size,
        "sha256": sha(args.output.read_bytes()), "members": len(files),
        "uncompressed_bytes": sum(len(blob) for blob in files.values()),
        "publication": args.publication, "crc_all_members": True,
        "extraction_and_sha_all_members": True, "evaluation_chain_rechecked": True,
        "capacity_rechecked": True,
    }
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
