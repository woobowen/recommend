"""Extract the pinned Beauty B0 checkpoint from its published ZIP member."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import zlib

URL = ("https://github.com/woobowen/recommend/releases/download/"
       "justin-research-delivery-20261121/order-checkpoints-beauty.zip")
ARCHIVE_SIZE = 1_323_991_237
ARCHIVE_SHA256 = "a9fcf1f8d8cd80dadd4bc666ea17770afd5a15c29478385b6e360bb58c852f4e"
MEMBER = "beauty/shuffle/seed_42/checkpoint_epoch=000_step=006500.ckpt"
COMPRESSED_OFFSET = 676_360_977
COMPRESSED_SIZE = 127_692_142
CRC32 = 1_150_142_759
EXPECTED_SIZE = 159_331_630
EXPECTED_SHA256 = "177e56c9cb45cf7cbd6afa98ad3db7c64a99ac9505cd002fad4d68a57879478c"


def fetch_checkpoint(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    digest = hashlib.sha256()
    size = 0
    crc = 0
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    start = COMPRESSED_OFFSET
    end = start + COMPRESSED_SIZE - 1
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".grid-b0-") as spool:
        deflated = Path(spool) / "deflated"
        checkpoint = Path(spool) / "checkpoint"
        receipt = subprocess.check_output([
            "curl", "--fail", "--silent", "--show-error", "--location",
            "--connect-timeout", "15", "--max-time", "240",
            "--range", f"{start}-{end}", "--output", str(deflated),
            "--write-out", "%{http_code} %{size_download} %{time_total}", URL,
        ], text=True)
        status, downloaded, seconds = receipt.split()
        print(f"member={MEMBER} range={start}-{end}/{ARCHIVE_SIZE} "
              f"status={status} downloaded_bytes={downloaded} seconds={seconds}", flush=True)
        if status != "206" or int(downloaded) != COMPRESSED_SIZE:
            raise IOError("The release asset did not return the expected member byte range")
        with deflated.open("rb") as compressed, checkpoint.open("xb") as target:
            for block in iter(lambda: compressed.read(1024 ** 2), b""):
                payload = decoder.decompress(block)
                digest.update(payload)
                size += len(payload)
                crc = zlib.crc32(payload, crc)
                target.write(payload)
            if not decoder.eof or decoder.unused_data or decoder.flush():
                raise IOError("Deflated ZIP member did not finish at the recorded extent")
        if size != EXPECTED_SIZE or digest.hexdigest() != EXPECTED_SHA256 or crc != CRC32:
            raise ValueError("Published member size, SHA-256 or ZIP member CRC differs")
        os.link(checkpoint, output)
        print(f"member_bytes={size} member_sha256={digest.hexdigest()} crc32={crc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    fetch_checkpoint(parser.parse_args().output)
