"""Unpack the single review ZIP and restore byte-identical logical aliases."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile


def safe(name):
    p = PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts and "\\" not in name


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("zip", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(args.zip) as archive:
        manifest = json.loads(archive.read("MANIFEST.json"))
        names = archive.namelist()
        expected = {"MANIFEST.json", *(item["stored_as"] for item in manifest.values())}
        if len(names) != len(expected) or set(names) != expected or not all(
                safe(n) for n in set(manifest) | expected):
            raise ValueError("review archive member identity")
        archive.extractall(args.output)
    for name, item in manifest.items():
        p = args.output / name
        if item["stored_as"] != name:
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.output / item["stored_as"], p)
        with p.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if p.stat().st_size != item["bytes"] or digest != item["sha256"]:
            raise ValueError(f"review archive member content: {name}")


if __name__ == "__main__":
    main()
