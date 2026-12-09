"""Resume GRID release restores from bounded ranges, with final payload SHA-256 verification."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from threading import Lock
import zipfile
import zlib

if __package__:
    from .acquire_grid_assets import log, verify
else:
    from acquire_grid_assets import log, verify


CHUNK = 4 * (1024 ** 2)
PRINT_LOCK = Lock()


def record(event, **fields):
    with PRINT_LOCK:
        log(event, **fields)


def read_range(url, size, start, stop):
    if not 0 <= start < stop <= size:
        raise ValueError(f"Request outside release asset: {start}:{stop}/{size}")
    with tempfile.TemporaryDirectory(prefix="ipa-grid-range-") as scratch:
        headers = Path(scratch) / "headers"
        output = Path(scratch) / "payload"
        argv = ["curl", "-fLsS", "--connect-timeout", "12", "--max-time", "90",
                "--retry", "2", "--retry-all-errors", "--retry-delay", "1", "--dump-header", str(headers),
                "--output", str(output),
                "--range", f"{start}-{stop - 1}", url]
        subprocess.run(argv, check=True)
        payload = output.read_bytes()
        ranges = re.findall(rb"^content-range:\s*bytes (\d+)-(\d+)/(\d+)\r?$",
                            headers.read_bytes(), re.IGNORECASE | re.MULTILINE)
    if not ranges or tuple(map(int, ranges[-1])) != (start, stop - 1, size) or len(payload) != stop - start:
        raise IOError(f"HTTP range size or Content-Range mismatch at {start}:{stop}/{size}")
    record("range_received", url=url, start=start, stop=stop, bytes=len(payload))
    return payload


class ReleaseFile(io.RawIOBase):
    """Serve ZIP metadata to zipfile without downloading other members."""

    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = origin + offset
        if self.position < 0:
            raise OSError("Seek before release start")
        return self.position

    def read(self, size=-1):
        start = self.position
        stop = self.size if size < 0 else min(self.size, start + size)
        if stop <= start:
            return b""
        result = read_range(self.url, self.size, start, stop)
        self.position = stop
        return result


def member_position(remote, name):
    with zipfile.ZipFile(remote) as archive:
        info = archive.getinfo(name)
    remote.seek(info.header_offset)
    header = remote.read(30)
    marker, version, flags, compression, _, _, _, _, _, name_len, extra_len = struct.unpack(
        "<4s5H3I2H", header)
    if marker != b"PK\x03\x04" or flags & 1 or compression != info.compress_type:
        raise OSError(f"Invalid ZIP local header: {name}")
    if remote.read(name_len).decode("utf-8" if flags & 2048 else "cp437") != name:
        raise OSError(f"ZIP central and local member names differ: {name}")
    return info, info.header_offset + 30 + name_len + extra_len


def chunk_file(url, size, start, stop, cache):
    target = cache / f"{start}-{stop}.part"
    if target.exists():
        if target.stat().st_size != stop - start:
            raise OSError(f"Corrupt cached range: {target}")
        return target
    payload = read_range(url, size, start, stop)
    temporary = target.with_suffix(".incomplete")
    with temporary.open("xb") as output:
        output.write(payload)
    temporary.replace(target)
    return target


def recover(root, target, remote, meta, start, count, compression, crc, threads):
    path = root / target
    if path.exists():
        record("reuse", path=str(path), **verify(path, meta))
        return
    cache = root / "range-cache" / target
    cache.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    end = start + count
    with ThreadPoolExecutor(max_workers=threads) as executor:
        jobs = [executor.submit(chunk_file, remote.url, remote.size, offset, min(end, offset + CHUNK), cache)
                for offset in range(start, end, CHUNK)]
        with tempfile.TemporaryDirectory(prefix=".assemble-", dir=path.parent) as scratch:
            temporary = Path(scratch) / "payload"
            if compression not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError("Unsupported ZIP compression")
            decoder = zlib.decompressobj(-zlib.MAX_WBITS) if compression == zipfile.ZIP_DEFLATED else None
            actual_crc = 0
            with temporary.open("xb") as output:
                for job in jobs:
                    data = job.result().read_bytes()
                    payload = decoder.decompress(data) if decoder is not None else data
                    output.write(payload)
                    actual_crc = zlib.crc32(payload, actual_crc)
            if decoder is not None and (not decoder.eof or decoder.unused_data or decoder.flush()):
                raise OSError(f"Incomplete deflate stream: {path}")
            if crc is not None and actual_crc != crc:
                raise OSError(f"ZIP CRC mismatch: {path}")
            verified = verify(temporary, meta)
            try:
                os.link(temporary, path)
            except FileExistsError:
                verify(path, meta)
    record("range_payload_verified", path=str(path), source=remote.url, range_start=start,
           range_stop=end, crc32=crc, **verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--include", required=True, nargs="+", help="Release filenames/direct destination basenames")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    entries = {name: (value, True) for name, value in manifest["archives"].items()}
    entries.update({value["name"]: (value, False) for value in manifest["files"]})
    record("range_restore_started", root=str(args.root), manifest=str(args.manifest),
           filenames=args.include, workers=args.workers, pid=os.getpid())
    failures = []
    for name in args.include:
        value, archived = entries[name]
        remote = ReleaseFile(value["url"], value["bytes"])
        try:
            if not archived:
                recover(args.root, name, remote, value, 0, remote.size, zipfile.ZIP_STORED,
                        None, args.workers)
                continue
            for member in value["members"]:
                if (args.root / member["destination"]).exists():
                    record("reuse", path=str(args.root / member["destination"]),
                           **verify(args.root / member["destination"], member))
                    continue
                info, start = member_position(remote, member["name"])
                if info.file_size != member["bytes"]:
                    raise ValueError(f"Published ZIP member size mismatch: {info.filename}")
                recover(args.root, member["destination"], remote, member, start, info.compress_size,
                        info.compress_type, info.CRC, args.workers)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            record("range_restore_failed", name=name, error=repr(error))
            failures.append(name)
    record("range_restore_finished", failures=failures)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
