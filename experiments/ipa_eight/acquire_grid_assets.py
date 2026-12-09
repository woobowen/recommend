"""Fetch verified GRID release artifacts into the assigned server asset root."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


def log(event, **fields):
    record = {"event": event, "utc": datetime.now(timezone.utc).isoformat(), **fields}
    print(json.dumps(record), flush=True)


def verify(path, record):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    size = path.stat().st_size
    if (size, actual) != (record["bytes"], record["sha256"]):
        raise OSError(f"Release file failed size/SHA-256 validation {path}: {size}, {actual}")
    return {"bytes": size, "sha256": actual}


def fetch(root, destination, record):
    path = root / destination
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        log("reuse", path=str(path), **verify(path, record))
        return path
    with tempfile.TemporaryDirectory(prefix=".acquire-", dir=path.parent) as spool:
        temporary = Path(spool) / "payload"
        argv = [
            "curl", "--fail", "--location", "--silent", "--show-error",
            "--connect-timeout", "15", "--max-time", "240", "--retry", "1",
            "--output", str(temporary), "--write-out", "%{http_code} %{size_download} %{time_total}",
            record["url"],
        ]
        log("fetch_start", path=str(path), argv=argv, source=record["source"])
        receipt = subprocess.check_output(argv, text=True).split()
        verified = verify(temporary, record)
        os.link(temporary, path)
    log("fetch_verified", path=str(path), http_status=receipt[0], elapsed_s=receipt[2], **verified)
    return path


def unpack(root, archive_name, archive):
    path = fetch(root, Path("archives") / archive_name, archive)
    with zipfile.ZipFile(path) as bundle:
        for member in archive["members"]:
            destination = root / member["destination"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                log("reuse_member", path=str(destination), archive=str(path), **verify(destination, member))
                continue
            with tempfile.TemporaryDirectory(prefix=".unpack-", dir=destination.parent) as spool:
                temporary = Path(spool) / "payload"
                with bundle.open(member["name"]) as source, temporary.open("xb") as output:
                    shutil.copyfileobj(source, output)
                verified = verify(temporary, member)
                os.link(temporary, destination)
            log("extract_verified", path=str(destination), member=member["name"], archive=str(path), **verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    log("started", manifest=str(args.manifest), root=str(args.root), pid=os.getpid())
    tasks = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for record in manifest["files"]:
            tasks.append(executor.submit(fetch, args.root, record["name"], record))
        for name, archive in manifest["archives"].items():
            tasks.append(executor.submit(unpack, args.root, name, archive))
        for task in tasks:
            task.result()
    log("complete", fully_verified_release_files_and_archives=len(tasks))


if __name__ == "__main__":
    main()
