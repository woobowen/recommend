"""Transport verified direct-release GRID B0 files through Windows OpenSSH."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess

from .acquire_grid_assets import verify


HERE = Path(__file__).resolve().parent
SERVER = Path("/data/bwwu/ipa-eight-20261209/assets/grid")
OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=12"]


def ssh(*args):
    return subprocess.check_output(["ssh.exe", *OPTS, "new-server", shlex.join(map(str, args))], text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    manifest = HERE / "grid_asset_downloads.json"
    record = next((value for value in json.loads(manifest.read_text())["files"]
                   if args.checkpoint.name == value["name"]), None)
    if record is None:
        parser.error("The local file name is not in the direct release manifest")
    verified = verify(args.checkpoint, record)
    if args.name not in ("beauty-decoder", "instruments-causal", "instruments-decoder",
                         "toys-causal", "toys-decoder"):
        parser.error("Unknown staging name")
    remote = SERVER / f"import-arch-{args.name}"
    ssh("mkdir", "-m", "700", remote)
    source = HERE / "import_grid_release.py"
    paths = [subprocess.check_output(["wslpath", "-w", str(path.resolve())], text=True).strip()
             for path in (source, args.checkpoint, args.log)]
    command = ["scp.exe", *OPTS, *paths, f"new-server:{remote}/"]
    print(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "argv": command,
                      "release": record["url"], **verified}), flush=True)
    subprocess.run(command, check=True)
    print(ssh("bash", "-c", 'set -eu; cd "$1"; '
              'PYTHONPATH=../acquisition-01 python3 -u import_grid_release.py '
              '../acquisition-01/grid_asset_downloads.json "$2" --staged-members . --root "$3" > install.log; '
              'cat install.log', "grid-import", remote, record["name"], SERVER), end="")


if __name__ == "__main__":
    raise SystemExit(main())
