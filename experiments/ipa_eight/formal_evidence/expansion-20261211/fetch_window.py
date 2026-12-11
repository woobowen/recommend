"""Collect the bounded server evidence over existing Windows OpenSSH."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import tarfile


def fetch(args):
    start = json.loads((args.monitor / "acceptance_readback.json").read_bytes())["started_at"]
    final = json.loads((args.monitor / "T30.json").read_bytes())["ended_capture_at"]
    remote = shlex.join(["/usr/bin/python3", "-B", "-", args.job, args.commit, start, final])
    input_path = Path(__file__).with_name("capture_window.py")
    args.raw.mkdir(parents=False, exist_ok=False)
    transport = args.monitor / "window-transfer.tar.gz"
    command = ["ssh.exe", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "new-server", remote]
    with input_path.open("rb") as source, transport.open("xb") as payload:
        subprocess.run(command, stdin=source, stdout=payload, check=True, timeout=120)

    seen = set()
    with tarfile.open(transport) as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if (not member.isfile() or path.is_absolute() or not path.parts or ".." in path.parts
                    or "\\" in member.name or member.name in seen):
                raise ValueError(f"Unsafe or duplicate remote member {member.name}")
            seen.add(member.name)
            destination = args.raw / member.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                stream.write(archive.extractfile(member).read())
    manifest = json.loads((args.raw / "files.json").read_bytes())
    if seen != {"files.json", *manifest["files"]}:
        raise ValueError("Remote members differ from the file manifest")
    for member, expected in manifest["files"].items():
        body = (args.raw / member).read_bytes()
        if len(body) != expected["bytes_copied"] or hashlib.sha256(body).hexdigest() != expected["sha256"]:
            raise ValueError(f"Remote file bytes changed: {member}")
    print(json.dumps({
        "transport": str(transport), "bytes": transport.stat().st_size,
        "sha256": hashlib.sha256(transport.read_bytes()).hexdigest(),
        "members": len(seen), "received_utc": datetime.now(timezone.utc).isoformat(),
        "server_start": start, "server_end": final, "source": str(input_path),
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commit")
    parser.add_argument("job")
    parser.add_argument("monitor", type=Path)
    parser.add_argument("raw", type=Path)
    fetch(parser.parse_args())
