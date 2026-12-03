"""Create and extract-verify one curated review ZIP with an outside digest."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import zipfile


SECRET = re.compile(rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}"
                    rb"|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{30,}")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("staged", type=Path)
    ap.add_argument("file", type=Path)
    args = ap.parse_args()
    root, output = args.staged.resolve(), args.file.resolve()
    if output.is_relative_to(root) or output.exists() or not root.is_dir():
        raise ValueError("invalid staging root or a ZIP already exists")
    members = {}
    seen = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"unexpected symlink: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"not a regular file: {path}")
        name = path.relative_to(root).as_posix()
        if any(part in {".git", "__pycache__", ".ssh", ".env"} or part.startswith(("id_rsa", "id_ed25519"))
               for part in PurePosixPath(name).parts):
            raise ValueError(f"unsafe member: {name}")
        if path.suffix in {".md", ".json", ".jsonl", ".py", ".sh", ".log", ".txt", ".csv", ".stdout", ".diff"}:
            with path.open("rb") as stream:
                for line in stream:
                    if SECRET.search(line):
                        raise ValueError(f"possible credential in {name}")
        content = sha(path)
        if content in seen:
            members[name] = dict(sha256=content, bytes=path.stat().st_size, stored_as=seen[content])
        else:
            seen[content] = name
            members[name] = dict(sha256=content, bytes=path.stat().st_size, stored_as=name)
    for prefix in ("source/", "evidence/", "references/", "requirements"):
        if not any(k.startswith(prefix) for k in members):
            raise ValueError(f"review material missing: {prefix}")
    pending = output.with_name(output.name + ".partial")
    # The immutable Git export uses epoch-zero tar metadata. Preserve
    # payload bytes and clamp unsupported legacy timestamps for ZIP.
    with zipfile.ZipFile(pending, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                         strict_timestamps=False) as archive:
        for k, receipt in members.items():
            if receipt["stored_as"] == k:
                archive.write(root / k, k)
        archive.writestr("MANIFEST.json", json.dumps(members, ensure_ascii=False, sort_keys=True, indent=2))
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".ed-review-unpack-") as tmp:
        directory = Path(tmp)
        with zipfile.ZipFile(pending) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or set(names) != {*seen.values(), "MANIFEST.json"}:
                raise ValueError("ZIP contains unexpected or duplicate members")
            if any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts or "\\" in n for n in names):
                raise ValueError("dangerous ZIP member")
            if archive.testzip() is not None:
                raise ValueError("invalid CRC")
            archive.extractall(directory)
        for k, receipt in members.items():
            extracted = directory / k
            stored = directory / receipt["stored_as"]
            if extracted != stored:
                extracted.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(stored, extracted)
            if extracted.stat().st_size != receipt["bytes"] or sha(extracted) != receipt["sha256"]:
                raise ValueError(f"extracted bytes differ: {k}")
    os.chmod(pending, 0o600)
    os.rename(pending, output)
    print(json.dumps(dict(path=str(output), bytes=output.stat().st_size, sha256=sha(output),
                          logical_files=len(members), stored_members=len(seen)+1), indent=2))


if __name__ == "__main__":
    main()
