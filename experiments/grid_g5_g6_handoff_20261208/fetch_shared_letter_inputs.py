"""Fetch only the four fixed public LETTER Instruments inputs by ZIP byte range."""
import argparse
import hashlib
from io import RawIOBase
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

URL = ("https://github.com/woobowen/recommend/releases/download/"
       "justin-experiments-20261123/letter-tiger-originals.zip")
SIZE = 1_796_126_400
PREFIX = "project/codex/letter_official_downstream_20261116/inputs/instruments/"
PINNED = {
    "semantic_ids.pt": (318709, "271f7fb478540414b5d65f4424092ddf9537ad92fbcd68b8cb09b19c090921dd"),
    "data/training/part-00000.tfrecord.gz": (544052, "6d1c8a523f9469d4e518ac1b79be599b02543c3671d73219a0ab4d52cd4a5dfc"),
    "data/evaluation/part-00000.tfrecord.gz": (569100, "bbe15f89bfdb6d164930c01125a70f7b69ebecb5b309e73d1f5d6bc5fe012167"),
    "data/testing/part-00000.tfrecord.gz": (613513, "b96a5883cfb18358b39fbf4c5eaa5d04fb36de152b2e2a33d8e43515703b2d75"),
}


class ReleaseZip(RawIOBase):
    def __init__(self):
        self.offset = 0
        self.downloaded = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        position = (0, self.offset, SIZE)[whence] + offset
        if position < 0:
            raise OSError("Negative ZIP offset")
        self.offset = position
        return position

    def tell(self):
        return self.offset

    def read(self, size=-1):
        if size == 0 or self.offset >= SIZE:
            return b""
        end = min(SIZE, self.offset + size) if size >= 0 else SIZE
        length = end - self.offset
        if length > 2_000_000 or self.downloaded + length > 5_000_000:
            raise OSError("The requested byte range exceeds the four-member budget")
        interval = f"{self.offset}-{end - 1}"
        request = Request(URL, headers={"Range": f"bytes={interval}", "User-Agent": "GRID-LETTER-inputs"})
        with urlopen(request, timeout=30) as response:
            if (response.status != 206 or
                    response.headers.get("Content-Range") != f"bytes {interval}/{SIZE}"):
                raise OSError("The release did not return the requested fixed range")
            payload = response.read(length + 1)
        if len(payload) != length:
            raise OSError("Incomplete release byte range")
        self.offset = end
        self.downloaded += length
        return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the four original files")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory already exists")
    verified = {}
    with ReleaseZip() as remote, ZipFile(remote) as archive:
        for path, expected in PINNED.items():
            member = PREFIX + path
            payload = archive.read(member)
            size, sha256 = len(payload), hashlib.sha256(payload).hexdigest()
            if (size, sha256) != expected:
                raise ValueError(f"SHA-256 or size mismatch for {path}")
            verified[path] = {"member": member, "bytes": size, "sha256": sha256, "payload": payload}
        downloaded = remote.downloaded
    args.output.mkdir(parents=True, exist_ok=False)
    for path, entry in verified.items():
        target = args.output / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(entry.pop("payload"))
    print(json.dumps({"url": URL, "archive_bytes": SIZE, "http_range_bytes": downloaded, "files": verified}, indent=2))


if __name__ == "__main__":
    main()
