"""Assemble one closeout review ZIP from the original core, fixed export and new evidence."""

import argparse
import ast
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ED = "lc_rec/beauty_llama_ed/"
CLOSEOUT = ED + "evidence/closeout-20261204/"
DEST = "evidence/closeout-20261204/"
OLD_SHA = "c494c0e43dd6deae450508ca4b547e77ac900cc9f19b7eebfa5696fccdbb007d"
ROW_MEMBER = "results/replay-users.original-lines.jsonl"
ORIGINS = "evidence/material-origins.json"
SECRETS = re.compile(rb"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----|\bgh[pousr]_[a-zA-Z0-9]{36,}\b|"
                     rb"\bgithub_pat_[a-zA-Z0-9_]{35,}\b|\bxox[abpors]-[a-zA-Z0-9-]{25,}\b")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()


def verify_inventory(archive):
    manifest = json.loads(archive.read("MANIFEST.json"))
    names = archive.namelist()
    assert len(names) == len(set(names)) and set(names) == set(manifest) | {"MANIFEST.json"}
    for name, record in manifest.items():
        parts = PurePosixPath(name).parts
        assert str(PurePosixPath(name)) == name and parts[0] != "/" and ".." not in parts
        assert not name.endswith(".zip") and "\\" not in name and "\x00" not in name
        mode = archive.getinfo(name).external_attr >> 16
        assert not stat.S_ISLNK(mode)
        raw = archive.read(name)
        assert len(raw) == record["bytes"] and digest(raw) == record["sha256"], name
        assert not SECRETS.search(raw), name
    assert archive.testzip() is None
    return manifest


def export_sources(path):
    with tarfile.open(path) as tar:
        assert all(member.isfile() for member in tar)
        source = {member.name: tar.extractfile(member).read() for member in tar}
    expected = dict(line.split("  ", 1)[::-1] for line in source["SOURCE.sha256"].decode().splitlines())
    assert {name: digest(raw) for name, raw in source.items() if name != "SOURCE.sha256"} == expected
    return source


def dependency_sources(deploy, roots):
    selected = set()
    vendor = "lc_rec/letter/vendor/LETTER/LETTER-LC-Rec"
    pending = list(roots | {name for name in deploy if name.startswith(ED)
                            and (name.endswith(".json") or name.endswith(".md") or
                                 (name.endswith(".py") and "/tools/" not in name))}
                   | {f"{vendor}/utils.py", f"{vendor}/config/ds_z2_bf16.json",
                      ED + "tools/deploy_snapshot.sh", ED + "tools/export_snapshot.py",
                      "lc_rec/shuffle_v2/a0_beauty_letter_aprime.json",
                      "lc_rec/shuffle_v2/a0_beauty_letter.json",
                      "lc_rec/shuffle/results/v2-a0-beauty-letter/final-r0/metrics.csv"})
    while pending:
        name = pending.pop()
        if name in selected:
            continue
        assert name in deploy, name
        selected.add(name)
        if not name.endswith(".py"):
            continue
        package = ".".join(PurePosixPath(name).parts[:-1])
        for node in ast.walk(ast.parse(deploy[name], filename=name)):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = importlib.util.resolve_name("." * node.level + base, package)
                modules = [base, *(base + "." + imported.name for imported in node.names)]
            else:
                continue
            for mod in modules:
                for candidate in (mod.replace(".", "/") + ".py", mod.replace(".", "/") + "/__init__.py"):
                    if candidate.startswith("lc_rec/") and candidate in deploy and candidate not in selected:
                        pending.append(candidate)
    return selected


def insert(archive, name, data):
    info = ZipInfo(name, date_time=(2026, 12, 4, 0, 0, 0))
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o600) << 16
    archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-core", type=Path, required=True)
    parser.add_argument("--execution-export", type=Path, required=True)
    parser.add_argument("--execution-commit", required=True)
    parser.add_argument("--historical-run", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--publication-readback", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    assert digest(args.old_core.read_bytes()) == OLD_SHA
    with ZipFile(args.old_core) as original:
        verify_inventory(original)
        payload = {name: original.read(name) for name in original.namelist() if name != "MANIFEST.json"}
    origins = json.loads(payload[ORIGINS])
    payload["evidence/historical-core-readme.original.md"] = payload.pop("README.md")
    for name in ("tools/prepare_core.py", "tools/verify_core.py"):
        historical = "evidence/historical-" + PurePosixPath(name).name
        payload[historical] = payload.pop(name)
        if name in origins:
            origins[historical] = origins.pop(name) | {"stored_as": historical}
    payload["README.md"] = (args.review_dir / "CORE_README.md").read_bytes()
    payload[ROW_MEMBER] = (args.review_dir / "v2/replay-users.original-lines.jsonl").read_bytes()
    origins.update(json.loads((args.review_dir / "v2/material-origins.json").read_bytes()))

    export = export_sources(args.execution_export)
    assert export["SOURCE.sha256"] == (args.review_dir / "server/current.SOURCE.sha256").read_bytes()
    runtime_paths = {name.removeprefix("source/") for name in payload if name.startswith("source/lc_rec/")}
    for path in sorted(dependency_sources(export, runtime_paths & export.keys())):
        raw = export[path]
        fname = "source/" + path
        payload[fname] = raw
        origins[fname] = dict(kind="EXACT_GIT_BLOB", commit=args.execution_commit, path=path,
                              bytes=len(raw), sha256=digest(raw), stored_as=fname)
    # Keep a single copy of each source manifest with the actual server readback.
    payload["source/SOURCE.sha256"] = export["SOURCE.sha256"]

    for path in ("generation/generation-runtime.json", "generation/generation-spec.json",
                 "metrics/completion.json", "metrics/arrays.npz", "metrics/metrics.csv",
                 "metrics/per_user.csv", "metrics/summary.json"):
        name = "results/" + path
        raw = (args.historical_run / path).read_bytes()
        payload[name] = raw
        origins[name] = dict(kind="ORIGINAL_HISTORICAL_RUN", commit="d372569b26a377db598d5e6cdc9b57b195e1ca71",
                             path="/data/bwwu/lc-rec/beauty-llama-ed-20261203/repair-final-r3/" + path,
                             sha256=digest(raw), bytes=len(raw), stored_as=name)
    result_root = "results/generation/final/"
    receipt = json.loads(payload[result_root + "completion.json"])
    for path, key in (("generation/generation-spec.json", "spec_sha256"),
                      ("generation/generation-runtime.json", "runtime_sha256")):
        assert digest(payload["results/" + path]) == receipt[key], path
    metric_info = json.loads(payload["results/metrics/completion.json"])["files"]
    assert all(digest(payload["results/metrics/" + k]) == v["sha256"] for k, v in metric_info.items())

    for path in sorted(args.review_dir.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        rel = path.relative_to(args.review_dir).as_posix()
        if rel in {"CORE_README.md", "server/current.SOURCE.sha256", "v2/replay-users.original-lines.jsonl",
                   "v2/material-origins.json"} or "__pycache__" in path.parts:
            continue
        assert not path.is_symlink(), path
        payload[DEST + rel] = path.read_bytes()
    payload[DEST + "publication-readback.json"] = args.publication_readback.read_bytes()
    payload[ORIGINS] = json_bytes(origins)

    # Deal with duplicate byte streams by making the alternate logical path
    # explicit; keep stable paths consumed by the audit programs.
    canonical_paths = {}
    duplicates = {}
    for name in sorted(payload, key=lambda n: (n.startswith(DEST), n)):
        key = digest(payload[name])
        if payload[name] and key in canonical_paths:
            duplicates[name] = canonical_paths[key]
        else:
            canonical_paths[key] = name
    for name in duplicates:
        del payload[name]
    payload[DEST + "content-aliases.json"] = json_bytes(duplicates)

    manifest = {name: dict(bytes=len(raw), sha256=digest(raw)) for name, raw in sorted(payload.items())}
    with ZipFile(args.output, "x") as archive:
        for name, raw in sorted(payload.items()):
            insert(archive, name, raw)
        insert(archive, "MANIFEST.json", json_bytes(manifest))
    with ZipFile(args.output) as archive:
        verified = verify_inventory(archive)
        assert set(verified) == set(manifest)
        counts = Counter()
        for info in archive.infolist():
            counts[info.filename.split("/")[0]] += info.compress_size
    print(json.dumps(dict(path=str(args.output), bytes=args.output.stat().st_size,
                          sha256=digest(args.output.read_bytes()), members=len(manifest) + 1,
                          compressed_bytes_by_root=counts, logical_aliases=duplicates), indent=2))


if __name__ == "__main__":
    main()
