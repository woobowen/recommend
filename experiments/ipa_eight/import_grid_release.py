"""Import only the required GRID members from an existing pinned release archive."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

if __package__:
    from .acquire_grid_assets import log, verify
else:
    from acquire_grid_assets import log, verify


def publish(target, source, member, mode):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".release-import-", dir=target.parent) as spool:
        payload = Path(spool) / "payload"
        with payload.open("xb") as stream:
            shutil.copyfileobj(source, stream)
        checked = verify(payload, member)
        try:
            os.link(payload, target)
        except FileExistsError:
            verify(target, member)
        log(mode, path=str(target), member=member["name"], **checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("release_name")
    parser.add_argument("--root", required=True, type=Path)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--archive", type=Path)
    sources.add_argument("--staged-members", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    release = manifest["archives"].get(args.release_name)
    if release is None:
        if args.archive:
            parser.error("Direct files require --staged-members")
        matches = [record for record in manifest["files"] if record["name"] == args.release_name]
        if len(matches) != 1:
            parser.error("Unknown or ambiguous release filename")
        release = {"members": [dict(matches[0], destination=args.release_name)]}
    if args.archive:
        log("source_archive_verified", path=str(args.archive), **verify(args.archive, release))
        with zipfile.ZipFile(args.archive) as archive:
            for member in release["members"]:
                with archive.open(member["name"]) as stream:
                    publish(args.root / member["destination"], stream, member, "extracted_member")
    else:
        for member in release["members"]:
            with (args.staged_members / member["destination"]).open("rb") as stream:
                publish(args.root / member["destination"], stream, member, "installed_member")


if __name__ == "__main__":
    main()
