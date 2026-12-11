"""Assemble, CRC check and extract the single formal expansion audit ZIP."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile
import zipfile

from experiments.ipa_eight.formal_server import source_names

IPA = "experiments/ipa_eight"
E = "experiments/experiment_e"
EVIDENCE = f"{IPA}/formal_evidence/expansion-20261211"
HISTORICAL_FILES = (
    f"{IPA}/FORMAL_LAUNCH.md", f"{IPA}/README.md", f"{IPA}/formal_grid_route.md",
    f"{IPA}/LLAMA_ROUTE.md", f"{IPA}/BENCHMARK.md", f"{IPA}/benchmark_results/RESULTS.md",
    f"{IPA}/benchmark_results/combined.json", f"{IPA}/lifecycle/README.md",
    f"{IPA}/lifecycle/evidence/verified-lifecycle.json",
    f"{IPA}/formal_evidence/postrun-20261211/README.md",
    f"{IPA}/formal_evidence/postrun-20261211/eta.json",
    f"{IPA}/formal_evidence/postrun-20261211/grid-phase-durations.json",
    f"{IPA}/formal_evidence/resolved-configs.json",
    f"{E}/evidence/postrun-20261211/README.md",
    f"{E}/evidence/postrun-20261211/review/e-review.md",
)
SECRET = re.compile(rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|"
                    rb"github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}")
CREDENTIAL_NAMES = {".env", ".netrc", "id_ed25519", "id_rsa", "credentials.json"}


def safe_path(name):
    path = PurePosixPath(name)
    if (path.is_absolute() or not path.parts or ".." in path.parts or "\\" in name
            or any(part in CREDENTIAL_NAMES for part in path.parts) or str(path) != name):
        raise ValueError(f"Unsafe ZIP path: {name}")


def git_archive(commit, names):
    data = subprocess.check_output(["git", "archive", commit, "--", *names])
    with tarfile.open(fileobj=BytesIO(data)) as archive:
        for member in archive:
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Expected source file, got {member.name}")
            yield member.name, archive.extractfile(member).read()


class Content:
    def __init__(self):
        self.members = {}
        self.by_hash = {}
        self.aliases = {}

    def add(self, name, data):
        safe_path(name)
        if name in self.members or name in self.aliases:
            raise ValueError(f"Logical ZIP name repeated: {name}")
        if SECRET.search(data):
            raise ValueError(f"Possible secret in {name}")
        digest = sha256(data).hexdigest()
        previous = self.by_hash.get(digest)
        if previous is not None:
            if self.members[previous] != data:
                raise ValueError("Unexpected SHA-256 collision")
            self.aliases[name] = previous
            return
        self.by_hash[digest] = name
        self.members[name] = data

    def file(self, name, path):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected regular local evidence file: {path}")
        self.add(name, path.read_bytes())


def write_archive(output, content):
    manifest = {name: {"sha256": sha256(data).hexdigest(), "bytes": len(data)}
                for name, data in content.members.items()}
    manifest_bytes = json.dumps({"files": manifest, "identical_content_at": content.aliases},
                                indent=2, ensure_ascii=False).encode() + b"\n"
    if output.exists():
        raise FileExistsError(output)
    temporary = output.with_suffix(".partial")
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in content.members.items():
            archive.writestr(name, data)
        archive.writestr("MANIFEST.json", manifest_bytes)
    with zipfile.ZipFile(temporary) as archive, tempfile.TemporaryDirectory(prefix="ipa-zip-extract-") as tmp:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != {*manifest, "MANIFEST.json"}:
            raise ValueError("ZIP member list does not match the manifest")
        for name in names:
            safe_path(name)
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC failed")
        archive.extractall(tmp)
        for name, expected in manifest.items():
            body = (Path(tmp) / name).read_bytes()
            if sha256(body).hexdigest() != expected["sha256"] or len(body) != expected["bytes"]:
                raise ValueError(f"Extracted bytes differ for {name}")
    temporary.rename(output)
    return {"file": str(output), "size_bytes": output.stat().st_size,
            "sha256": sha256(output.read_bytes()).hexdigest(), "members": len(manifest) + 1,
            "deduplicated_logical_names": len(content.aliases),
            "checks": ["manifest membership", "path safety", "secret patterns", "CRC", "full extraction and SHA-256"]}


def assemble(args):
    content = Content()
    for path, data in git_archive(args.public_commit, (EVIDENCE,)):
        content.add("published/" + path.removeprefix(EVIDENCE + "/"), data)
    for label, commit in (("expanded", args.execution_commit), ("original", args.original_commit)):
        for path, data in git_archive(commit, source_names(commit)):
            content.add(f"source/{label}/{path}", data)
    for path, data in git_archive(args.public_commit, HISTORICAL_FILES):
        content.add(f"historical-and-protocol/{path}", data)
    for name in ("AGENTS.md", "PROJECT_RULES.md", "REMOTE_EXECUTION.md",
                 "GRID_IPA_Eight_Variants_Research_Design_20261209.md"):
        content.file(f"requirements/{name}", args.rules / name)
    for path in sorted(args.raw.rglob("*")):
        if path.is_file():
            content.file("server/" + path.relative_to(args.raw).as_posix(), path)
    content.file("readback/github.json", args.github_readback)
    content.file("before/original-observation.json", args.initial_observation)
    changes = subprocess.check_output(["git", "diff", "--binary", args.code_parent, args.execution_commit,
                                       "--", IPA, "tools/sid-extensions-prep/runner.py"])
    content.add("source/production-changes.diff", changes)
    root = (
        "# GRID / Semantic ID 八方法正式扩展审核包\n\n"
        "运行、核验范围和各项证据入口见 published/README.md。"
        "服务器记录的来源与读取范围见 server/files.json。"
        "两套部署源码按 source/expanded 和 source/original 的逻辑路径组织。"
        "相同文件只保存一次，MANIFEST.json 的 identical_content_at 连接逻辑路径与实际成员。"
        "readback/github.json 提供执行提交、证据提交和服务器部署的对应。\n"
    )
    content.add("README.md", root.encode())
    return write_archive(args.output, content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("execution_commit", "original_commit", "code_parent", "public_commit"):
        parser.add_argument(key)
    for key in ("raw", "initial_observation", "github_readback", "rules", "output"):
        parser.add_argument(key, type=Path)
    print(json.dumps(assemble(parser.parse_args()), indent=2, ensure_ascii=False))
