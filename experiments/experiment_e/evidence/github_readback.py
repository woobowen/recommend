"""Verify the published ref, every Experiment E Git blob and critical file bytes."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


PATH = "experiments/experiment_e"
REPO = "woobowen/recommend"
BRANCH = "wbw-sid-order"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("git_root", type=Path)
    parser.add_argument("commit")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    git = ["git", "-C", str(args.git_root)]
    expected_ref = args.commit + "\trefs/heads/" + BRANCH
    remote_ref = subprocess.check_output([*git, "ls-remote", "origin", f"refs/heads/{BRANCH}"]).decode().strip()
    assert remote_ref == expected_ref
    tree = subprocess.check_output([*git, "rev-parse", f"{args.commit}:{PATH}"]).decode().strip()
    reference = json.loads(subprocess.check_output(["gh", "api", f"repos/{REPO}/git/commits/{args.commit}"]))
    assert reference["sha"] == args.commit
    published_experiment_tree = json.loads(
        subprocess.check_output(["gh", "api", f"repos/{REPO}/git/trees/{tree}?recursive=1"]))
    assert not published_experiment_tree.get("truncated")
    remote = {row["path"]: row["sha"] for row in published_experiment_tree["tree"] if row["type"] == "blob"}
    raw_local = subprocess.check_output([*git, "ls-tree", "-rz", args.commit, PATH])
    local = {}
    for line in raw_local.decode().strip("\0").split("\0"):
        info, path = line.split("\t", 1)
        local[str(Path(path).relative_to(PATH))] = info.split()[-1]
    assert local == remote
    checked = {}
    critical = ["README.md", "RESULTS.md", "grid.json", "llama.json", "grid_route.py", "llama_route.py",
                "train.py", "objective.py", "server.py", "evidence/independent-review.md"]
    for name in critical:
        full = PATH + "/" + name
        body = subprocess.check_output([
            "gh", "api", "-H", "Accept: application/vnd.github.raw+json",
            f"repos/{REPO}/contents/{full}?ref={args.commit}"])
        local_bytes = subprocess.check_output([*git, "show", f"{args.commit}:{full}"])
        if body != local_bytes:
            raise ValueError(f"publication bytes differ from reviewed Git blob: {name}")
        checked[name] = hashlib.sha256(body).hexdigest()
    output = {"commit": args.commit, "ref": remote_ref, "tree": tree,
              "github_directory": f"https://github.com/{REPO}/tree/{args.commit}/{PATH}",
              "verified_remote_blobs": len(remote), "critical_raw_sha256": checked}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output))


if __name__ == "__main__":
    main()
