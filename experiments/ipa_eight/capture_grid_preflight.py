"""Copy the GRID CPU and asset evidence through the existing Windows SSH transport."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


REMOTE = r"""
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

root = Path("/data/bwwu/ipa-eight-20261209/assets/grid")
files = {}
catalogs = {}
selected = [
    "acquisition-01/*", "acquisition-02/*", "import-native-instruments-01/*.log",
    "import-native-instruments-01/import_grid_release.py", "import-ed-01/*.log",
    "import-arch-*/*.log", "import-arch-*/import_grid_release.py",
    "cpu-01/*.log", "cpu-02/*.log", "cpu-*/source-archive.sha256",
    "cpu-02/grid-beauty-ed-42/check.json", "cpu-02/grid-beauty-ed-42/evaluation/*.jsonl",
    "cpu-queue-01/status.log", "cpu-queue-01/exit-code.txt",
    "cpu-queue-01/results/*.log", "cpu-queue-01/results/*/check.json",
    "cpu-queue-01/results/*/evaluation/*.jsonl",
]
for pattern in selected:
    for path in sorted(root.glob(pattern)):
        if path.suffix not in (".py", ".log", ".txt", ".json", ".jsonl", ".sha256") or not path.is_file():
            continue
        data = path.read_bytes()
        files[str(path.relative_to(root))] = {
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "file_mtime_ns_after_read": path.stat().st_mtime_ns,
            "contents": base64.b64encode(data).decode(),
        }
for path in sorted(root.glob("cpu-queue-01/results/*/catalog.json")) + list(root.glob("cpu-02/*/catalog.json")):
    check = path.with_name("check.json")
    if not check.is_file():
        continue
    data = path.read_bytes()
    record = json.loads(data)
    dataset = record["dataset"].lower()
    if dataset in catalogs and catalogs[dataset]["contents"] != base64.b64encode(data).decode():
        raise ValueError(f"Catalog disagrees between independent {dataset} B0 routes")
    catalogs[dataset] = {
        "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        "checked_source_path": str(path.relative_to(root)),
        "contents": base64.b64encode(data).decode(),
    }
print(json.dumps({"read_finished_utc": datetime.now(timezone.utc).isoformat(),
                  "remote_root": str(root), "atomic_across_members": False,
                  "files": files, "catalogs": catalogs}))
"""


def materialize(root, name, record):
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe evidence path: {name}")
    contents = base64.b64decode(record.pop("contents"), validate=True)
    if len(contents) != record["bytes"] or hashlib.sha256(contents).hexdigest() != record["sha256"]:
        raise ValueError(f"Evidence readback failed: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".capture")
    temporary.write_bytes(contents)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_root", type=Path)
    args = parser.parse_args()
    command = ["ssh.exe", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "new-server",
               shlex.join(("python3", "-c", REMOTE))]
    snapshot = json.loads(subprocess.check_output(command))
    target = args.evidence_root / "grid-preflight"
    for name, record in snapshot["files"].items():
        materialize(target, name, record)
    for dataset, record in snapshot["catalogs"].items():
        materialize(args.evidence_root / "catalogs", f"{dataset}.json", record)
    (target / "capture-manifest.json").write_text(json.dumps(snapshot, indent=2) + "\n")


if __name__ == "__main__":
    main()
