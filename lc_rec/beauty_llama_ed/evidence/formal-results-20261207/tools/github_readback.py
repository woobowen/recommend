"""Check the results ref and fetch key published files by full commit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen


BRANCH = "wbw-lc-rec-shuffle-v2"
PREFIX = "lc_rec/beauty_llama_ed/evidence/formal-results-20261207"
FILES = (
    "INDEX.md", "RESULTS.md", "PRIMARY_TABLES.md", "REVIEW.md",
    "runtime/RUNTIME_AUDIT.md", "runtime/raw/output/training/complete.json",
    "runtime/raw/output/chain/status.json", "runtime/raw/runner/evaluation/cleanup.json",
    "metrics/REVIEW.md", "metrics/recomputed-metrics.json",
    "comparison/README.md", "comparison/official/metrics.csv", "comparison/official/effects.csv",
    "comparison/recomputed/statistics-audit.json", "comparison/non-author-metrics-review.md",
    "NONAUTHOR_OUTCOMES.md",
)


def run(repo, *argv):
    return subprocess.check_output(["git", "-C", str(repo), *argv])


def verify(repo, commit):
    ref = f"refs/heads/{BRANCH}"
    remote = run(repo, "ls-remote", "--exit-code", "origin", ref).decode().strip()
    if remote != f"{commit}\t{ref}":
        raise ValueError(f"Published ref differs {remote}")

    def readback(name):
        path = f"{PREFIX}/{name}"
        source = f"https://raw.githubusercontent.com/woobowen/recommend/{commit}/{path}"
        expected = run(repo, "show", f"{commit}:{path}")
        with urlopen(source, timeout=25) as response:
            actual = response.read()
        if actual != expected:
            raise ValueError(f"Remote bytes differ {path}")
        return name, {"bytes": len(actual), "sha256": hashlib.sha256(actual).hexdigest()}

    with ThreadPoolExecutor(max_workers=6) as pool:
        files = dict(pool.map(readback, FILES))
    return {"ref": ref, "commit": commit, "remote_files_identical": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("commit")
    args = parser.parse_args()
    print(json.dumps(verify(args.repo, args.commit), indent=2))


if __name__ == "__main__":
    main()
