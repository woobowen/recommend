"""Build or verify one lossless LETTER Beauty ED audit ZIP."""

import argparse
import gzip
import hashlib
import json
import os
import re
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np


MANIFEST = "SHA256SUMS.txt"
BLOCK_SIZE = 1 << 20
EXCLUDED = {".bin", ".ckpt", ".pt", ".pth", ".safetensors", ".tar", ".tgz", ".zip"}
WINDOWS_SPECIAL = {"aux", "con", "nul", "prn",
                   *(f"{prefix}{index}" for prefix in ("com", "lpt") for index in range(1, 10))}
SECRET = re.compile(
    rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    rb"|\b(?:github_pat_|gh[pousr]_)[A-Za-z0-9_]{22,}"
    rb"|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
    rb"|\bsk-(?:proj-|live-|ant-)?[A-Za-z0-9_-]{24,}"
    rb"|\bhf_[A-Za-z0-9]{30,}"
    rb"|\bxox[baprs]-[A-Za-z0-9-]{20,}"
    rb"|(?:bearer|password|client[_ -]?secret|access[_ -]?token)\s*[:= ]\s*[\"']?[A-Za-z0-9_./+@=-]{20,}",
    re.I,
)


def check_name(name):
    path = PurePosixPath(name)
    if (
        not re.fullmatch(r"[A-Za-z0-9._/-]+", name)
        or path.is_absolute()
        or path.as_posix() != name
        or any(
            part.casefold() in {".", "..", ".git", ".ssh", ".env"}
            or part.endswith(".")
            or part.split(".", 1)[0].casefold() in WINDOWS_SPECIAL
            for part in path.parts
        )
        or path.suffix.casefold() in EXCLUDED
    ):
        raise ValueError(f"Unsafe or excluded member {name}")


def inspect_stream(stream, name, *, scan=True, unicode_width=0):
    sha = hashlib.sha256()
    size = 0
    carry = b""
    for block in iter(lambda: stream.read(BLOCK_SIZE), b""):
        sha.update(block)
        size += len(block)
        if scan:
            content = block[::unicode_width] if unicode_width else block
            if SECRET.search(carry + content):
                raise ValueError(f"Potential credential in {name}")
            carry = content[-512:]
    return {"sha256": sha.hexdigest(), "bytes": size}


def check_archive(archive):
    seen = set()
    for info in archive.infolist():
        name = info.filename
        check_name(name)
        mode = info.external_attr >> 16
        if (
            name.casefold() in seen
            or info.is_dir()
            or info.flag_bits & 1
            or stat.S_IFMT(mode) not in (0, stat.S_IFREG)
        ):
            raise ValueError(f"Duplicate or unsafe archive record {name}")
        seen.add(name.casefold())
    if archive.testzip() is not None:
        raise ValueError("ZIP CRC validation failed")


def inspect_payload(path, name):
    if path.suffix == ".npz":
        with zipfile.ZipFile(path) as archive:
            check_archive(archive)
            for inner in archive.namelist():
                if not inner.endswith(".npy"):
                    raise ValueError(f"Unexpected NPZ member {name}/{inner}")
                with archive.open(inner) as stream:
                    version = np.lib.format.read_magic(stream)
                    _, _, dtype = np.lib.format._read_array_header(stream, version)
                    if dtype.hasobject:
                        raise ValueError(f"Pickled NumPy member {name}/{inner}")
                    inspect_stream(stream, f"{name}/{inner}", scan=dtype.kind in "SU",
                                   unicode_width=4 if dtype.kind == "U" else 0)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            inspect_stream(stream, name)
    with path.open("rb") as stream:
        return inspect_stream(stream, name, scan=path.suffix not in {".gz", ".npz"})


def collect(folder):
    files = {}
    for path in sorted(folder.rglob("*")):
        name = path.relative_to(folder).as_posix()
        if path.is_symlink():
            raise ValueError(f"Symbolic link {name}")
        if path.is_dir():
            continue
        check_name(name)
        if not path.is_file():
            raise ValueError(f"Special file {name}")
        if name != MANIFEST:
            files[name] = inspect_payload(path, name)
    if not files:
        raise ValueError("Empty audit package")
    return files


def manifest_text(files):
    return "".join(f"{info['sha256']}  {name}\n" for name, info in files.items())


def verify(file, expected=None):
    with zipfile.ZipFile(file) as archive, tempfile.TemporaryDirectory(prefix="ed-review-extract-") as folder:
        check_archive(archive)
        archive.extractall(folder)
        root = Path(folder)
        files = collect(root)
        if (
            set(archive.namelist()) != {*files, MANIFEST}
            or (root / MANIFEST).read_text(encoding="utf-8") != manifest_text(files)
            or (expected is not None and expected != files)
        ):
            raise ValueError("Extracted contents and manifest differ")
    with file.open("rb") as stream:
        receipt = inspect_stream(stream, file.name, scan=False)
    receipt.update(
        file=file.name,
        members=len(files) + 1,
        total_payload_bytes=sum(info["bytes"] for info in files.values()),
        largest_payloads=sorted(files.items(), key=lambda row: -row[1]["bytes"])[:10],
        checked=["paths", "member types", "duplicates", "CRC", "actual extraction",
                 "member SHA-256", "credential patterns"],
    )
    return receipt


def build(folder, file):
    partial = file.with_name(file.name + ".part")
    if file.exists() or partial.exists():
        raise FileExistsError(file)
    files = collect(folder)
    with zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in files:
            archive.write(folder / name, name)
        archive.writestr(MANIFEST, manifest_text(files))
    receipt = verify(partial, files)
    os.replace(partial, file)
    receipt["file"] = file.name
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_file", type=Path)
    parser.add_argument("--source", type=Path, help="Build from this evidence directory")
    args = parser.parse_args()
    result = build(args.source, args.zip_file) if args.source else verify(args.zip_file)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
