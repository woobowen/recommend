"""Fetch only the byte range needed for the pinned Beauty B0 ZIP member."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
import tempfile
import time
import urllib.request
import zipfile

URL = ("https://github.com/woobowen/recommend/releases/download/"
       "justin-research-delivery-20261121/order-checkpoints-beauty.zip")
SIZE = 1_323_991_237
MEMBER = "beauty/shuffle/seed_42/checkpoint_epoch=000_step=006500.ckpt"
EXPECTED_SIZE = 159_331_630
EXPECTED_SHA256 = "177e56c9cb45cf7cbd6afa98ad3db7c64a99ac9505cd002fad4d68a57879478c"
CHUNK = 4 * 1024 ** 2


class RangeFile(io.RawIOBase):
    def __init__(self):
        self.offset = 0
        self.transferred = 0
        self.cache_start = 0
        self.cache = b""

    def seekable(self):
        return True

    def seek(self, offset, whence=os.SEEK_SET):
        self.offset = {os.SEEK_SET: 0, os.SEEK_CUR: self.offset, os.SEEK_END: SIZE}[whence] + offset
        return self.offset

    def tell(self):
        return self.offset

    def read(self, length=-1):
        if self.offset >= SIZE or length == 0:
            return b""
        end = SIZE - 1 if length < 0 else min(SIZE - 1, self.offset + length - 1)
        if self.cache_start <= self.offset and end < self.cache_start + len(self.cache):
            data = self.cache[self.offset - self.cache_start:end - self.cache_start + 1]
        else:
            data = self._fetch(self.offset, end)
            self.transferred += len(data)
        self.offset = end + 1
        return data

    def _fetch(self, start, end):
        expected = end - start + 1
        if expected > 16 * 1024 ** 2:
            raise ValueError(f"Unexpectedly large range: {expected}")
        request = urllib.request.Request(
            URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": "grid-b0-asset"}
        )
        wanted = f"bytes {start}-{end}/{SIZE}"
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=35) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != wanted:
                        raise IOError(f"Expected {wanted}, got {response.headers.get('Content-Range')}")
                    data = response.read()
                if len(data) != expected:
                    raise IOError("Truncated HTTP range")
                return data
            except (OSError, IOError) as error:
                print(f"range={wanted} attempt={attempt + 1} error={error}", flush=True)
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)

    def cache_member(self, member):
        # Include the local ZIP header. The central directory stays separately
        # validated by zipfile, which also checks the uncompressed member CRC.
        start = member.header_offset
        self.seek(start)
        header = self.read(30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError("Malformed checkpoint local ZIP header")
        names = int.from_bytes(header[26:28], "little")
        extras = int.from_bytes(header[28:30], "little")
        stop = start + 30 + names + extras + member.compress_size
        with ThreadPoolExecutor(max_workers=8) as pool:
            parts = pool.map(lambda offset: self._fetch(offset, min(stop, offset + CHUNK) - 1),
                             range(start, stop, CHUNK))
            self.cache = b"".join(parts)
        self.cache_start = start
        self.transferred += len(self.cache)


def fetch_checkpoint(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    digest = hashlib.sha256()
    size = 0
    source = RangeFile()
    temporary = None
    try:
        with zipfile.ZipFile(source) as archive:
            member = archive.getinfo(MEMBER)
            if member.file_size != EXPECTED_SIZE:
                raise ValueError("Unexpected checkpoint byte size")
            source.cache_member(member)
            with archive.open(member) as loaded, tempfile.NamedTemporaryFile(
                dir=output.parent, prefix=".grid-b0-", delete=False
            ) as target:
                temporary = Path(target.name)
                for chunk in iter(lambda: loaded.read(8 * 1024 ** 2), b""):
                    digest.update(chunk)
                    size += len(chunk)
                    target.write(chunk)
        if size != EXPECTED_SIZE or digest.hexdigest() != EXPECTED_SHA256:
            raise ValueError("Pinned checkpoint identity differs")
        os.link(temporary, output)
        print(f"member={MEMBER} bytes={size} sha256={digest.hexdigest()}")
        print(f"archive_bytes={SIZE} transferred_bytes={source.transferred}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    fetch_checkpoint(parser.parse_args().output)
