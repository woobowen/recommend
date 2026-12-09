"""Package the review evidence, exact source snapshots and run-to-Git correspondence."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import zipfile

E = "experiments/experiment_e/"
IPA = "experiments/ipa_eight/"
E_FILES = (
    "README.md", "GRID_ROUTE.md", "objective.py", "runtime.py", "run_job.py", "server.py",
    "train.py", "evaluate.py", "grid_route.py", "llama_route.py",
    "grid.json", "llama.json", "llama_assets.json",
    "validation-llama.json", "grid_native", "llama_native",
)
SECRET = re.compile(
    rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|"
    rb"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{35,}|"
    rb"hf_[A-Za-z0-9]{30,}|(?i:Authorization: Bearer )[A-Za-z0-9_.-]{24,}"
)


def git(*args):
    return subprocess.check_output(["git", *args])


def paths(commit, patterns):
    raw = git("ls-tree", "-r", "--name-only", "-z", commit, *patterns)
    return [value.decode() for value in raw.rstrip(b"\0").split(b"\0") if value]


def git_file(commit, path):
    return git("show", f"{commit}:{path}")


class Bundle:
    def __init__(self, archive):
        self.archive = archive
        self.hashes = {}

    def add(self, name, data):
        path = PurePosixPath(name)
        if (name in self.hashes or path.is_absolute() or ".." in path.parts or "\\" in name
                or SECRET.search(data)):
            raise ValueError(f"unsafe, sensitive or duplicate member: {name}")
        self.archive.writestr(name, data)
        self.hashes[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    def read(self, name, path):
        self.add(name, path.read_bytes())

    def snapshot(self, publication, commits):
        shared = {}
        published_receipts = {}
        for path in paths(publication, [IPA, *(E + path for path in E_FILES)]):
            if path.startswith(IPA + "evidence/"):
                continue
            data = git_file(publication, path)
            if path.startswith((IPA + "results/jobs/", IPA + "results/review/")):
                published_receipts["publication/" + path] = hashlib.sha256(data).hexdigest()
                continue
            shared[path] = data
            self.add("publication/" + path, data)
        for commit in commits:
            used = {}
            for path in paths(commit, [IPA, *(E + path for path in E_FILES)]):
                data = git_file(commit, path)
                if shared.get(path) == data:
                    used[path] = "publication/" + path
                else:
                    member = f"run-versions/{commit}/{path}"
                    self.add(member, data)
                    used[path] = member
            self.add(f"run-versions/{commit}/source-map.json",
                     json.dumps(used, indent=2, ensure_ascii=False).encode() + b"\n")
        return published_receipts


def build(args):
    temp = args.output.with_suffix(".zip.pending")
    if args.output.exists() or temp.exists():
        raise FileExistsError(args.output)
    with zipfile.ZipFile(temp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        bundle = Bundle(archive)
        published_receipts = bundle.snapshot(args.publication, args.run_commits)
        mirrors = {}
        for name in ("AGENTS.md", "PROJECT_RULES.md", "REMOTE_EXECUTION.md",
                     "GRID_IPA_Eight_Variants_Research_Design_20261209.md"):
            bundle.read("requirements/" + name, args.rules / name)
        for path in sorted(args.evidence.rglob("*")):
            if not path.is_file() or path.is_symlink() or path.suffix not in {".json", ".jsonl", ".csv", ".txt", ".log", ".md", ".py"}:
                continue
            relative = path.relative_to(args.evidence).as_posix()
            member = "evidence/" + relative
            data = path.read_bytes()
            canonical = "publication/" + IPA + relative
            if relative.startswith("results/") and canonical in bundle.hashes:
                if hashlib.sha256(data).hexdigest() != bundle.hashes[canonical]["sha256"]:
                    raise ValueError(f"published matrix or coverage differs: {relative}")
                mirrors[member] = canonical
                continue
            bundle.add(member, data)
        by_digest = {record["sha256"]: name for name, record in bundle.hashes.items()}
        for repository_name, digest in published_receipts.items():
            mirrors[repository_name] = by_digest[digest]
        bundle.add("identical-file-locations.json",
                   json.dumps(mirrors, ensure_ascii=False, indent=2).encode() + b"\n")
        changed = [path for path in paths(args.publication, [IPA])
                   if path.endswith(".py") or path.endswith("/README.md")]
        bundle.add("implementation.diff", git("diff", args.base, args.publication, "--", *changed))
        bundle.add("START_HERE.md", (
            "# 八项 IPA 审核材料\n\n"
            "实际方案及入口在 publication/experiments/ipa_eight/README.md。"
            "publication/experiments/ipa_eight/results/matrix.csv 包含全部 104 格。"
            "逐次原始 runner 记录和实验记录在 evidence/raw/。"
            "每个运行版本的 source-map.json 指向包内对应源码。"
            "requirements 保留完整研究设计与适用项目规范。"
            "identical-file-locations.json 标明归并的逐字节相同文件位置。\n\n"
            f"GitHub 固定发布提交为 {args.publication}。\n"
        ).encode())
        manifest = dict(bundle.hashes)
        bundle.add("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode() + b"\n")
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(manifest) + 1:
            raise ValueError("ZIP CRC or member count failed")
        if not {
            "START_HERE.md", "publication/experiments/ipa_eight/results/matrix.csv",
            "publication/experiments/ipa_eight/NON_AUTHOR_REVIEW.md",
        }.issubset(set(archive.namelist())):
            raise ValueError("missing required review artifact")
        for member, expected in manifest.items():
            data = archive.read(member)
            if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
                raise ValueError(f"ZIP member check failed: {member}")
    temp.rename(args.output)
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(json.dumps({"path": str(args.output), "bytes": args.output.stat().st_size,
                      "sha256": digest, "members": len(manifest) + 1}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", required=True)
    parser.add_argument("--publication", required=True)
    parser.add_argument("--run-commits", nargs="+", required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    build(parser.parse_args())
