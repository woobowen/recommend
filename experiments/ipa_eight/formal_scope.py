"""Campaign execution policy, separate from the frozen research matrix."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import uuid

from .formal_matrix import METHODS


SCOPE_FILE = "execution-scope.json"
MATRIX_GUARD = {"execution_scope_required": 1}


def utc():
    return datetime.now(timezone.utc).isoformat()


def matrix_digest(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def publish_json(path, value):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def read_scope(output, plan):
    scope_path = output / SCOPE_FILE
    if not scope_path.is_file():
        matrix_path = output / "matrix.json"
        intent = output / "cutover" / "execution-scope-install-intent.json"
        if intent.exists() or (matrix_path.is_file() and read_json(matrix_path).get("execution_scope_required") is not None):
            raise ValueError("The campaign requires a persisted execution scope")
        return None
    scope = read_json(scope_path)
    methods = scope.get("allowed_llama_methods")
    if (scope.get("schema") != 1 or scope.get("campaign") != output.name
            or scope.get("research_matrix_sha256") != matrix_digest(plan)
            or type(scope.get("revision")) is not int or scope["revision"] < 1
            or not isinstance(methods, list) or methods != [method for method in METHODS if method in methods]):
        raise ValueError("Invalid execution scope for this campaign and research matrix")
    return scope


def allows(scope, job):
    return scope is None or job["family"] == "grid" or job["method"] in scope["allowed_llama_methods"]


def install(output, predecessor, commit, methods):
    """Install the policy on the legacy 80-cell run while every held cell is pristine."""
    if (not re.fullmatch(r"ipa-formal-[a-z0-9-]+", predecessor)
            or not re.fullmatch(r"[0-9a-f]{40}", commit)
            or methods != [method for method in METHODS if method in methods]):
        raise ValueError("Invalid runner, commit, or LLaMA method list")
    with (output / ".execution-scope.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / SCOPE_FILE
        matrix_path = output / "matrix.json"
        queue = read_json(output / "queue.json")
        if queue.get("job_id") != predecessor or queue.get("commit") != commit or queue.get("outcome"):
            raise ValueError("The expected active predecessor no longer owns the queue")
        plan = read_json(matrix_path)
        plan.pop("execution_scope_required", None)
        if len(plan["jobs"]) != 80 or len(queue["jobs"]) != 80:
            raise ValueError("Scope installation requires the expanded research matrix")
        deferred = [job["id"] for job in plan["jobs"]
                    if job["family"] == "llama" and job["method"] not in methods]
        if not deferred or any(queue["jobs"][name]["state"] != "PENDING"
                               or queue["jobs"][name]["attempts"] for name in deferred):
            raise ValueError("Inspect all previously claimed, started or finished deferred cells")
        pending = output / "cutover" / "execution-scope-install-intent.json"
        recorded = read_json(pending) if pending.exists() else None
        if path.exists():
            raise FileExistsError("Execution scope already installed")
        if recorded is None:
            for name in deferred:
                root = output / "jobs" / name
                if root.exists() or root.is_symlink():
                    raise FileExistsError(f"Inspect existing path for deferred cell {name}")
            recorded = {"predecessor_job_id": predecessor, "predecessor_commit": commit,
                        "deferred_ids": deferred, "allowed_llama_methods": methods, "at": utc()}
            publish_json(pending, recorded)
        if (recorded["predecessor_job_id"], recorded["predecessor_commit"], recorded["deferred_ids"],
                recorded["allowed_llama_methods"]) != (predecessor, commit, deferred, methods):
            raise ValueError("Scope installation intent differs")
        guards = {}
        for name in deferred:
            root = output / "jobs" / name
            try:
                root.mkdir(mode=0o500)
            except FileExistsError:
                pass  # Recover an interrupted installation only for its exact pristine set.
            info = root.lstat()
            if (not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o500
                    or info.st_uid != os.getuid() or any(root.iterdir()) or os.access(root, os.W_OK)):
                raise RuntimeError(f"Deferred launch path is not empty and write-fenced: {name}")
            guards[name] = {"mode": "0500", "uid": info.st_uid, "inode": info.st_ino, "device": info.st_dev}
        publish_json(matrix_path, {**plan, **MATRIX_GUARD})
        scope = {
            "schema": 1, "revision": 1, "campaign": output.name,
            "research_matrix_sha256": matrix_digest(plan), "allowed_llama_methods": methods,
            "reason": "user_deferred_pending_grid_review", "effective_at": utc(),
            "predecessor_job_id": predecessor, "predecessor_commit": commit,
            "initial_legacy_launch_guards": guards,
        }
        publish_json(path, scope)
        return scope


def extend(output, revision, methods, approval):
    """Apply a later explicit approval while the campaign has no coordinator."""
    if not approval.strip() or not methods or len(methods) != len(set(methods)):
        raise ValueError("Name each newly authorized method and record the explicit approval")
    with (output / ".campaign.lock").open("r+b") as campaign_lock:
        fcntl.flock(campaign_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (output / ".execution-scope.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan = read_json(output / "matrix.json")
            if plan.pop("execution_scope_required", None) != 1:
                raise ValueError("Expected a scoped campaign matrix")
            scope = read_scope(output, plan)
            allowed = set(scope["allowed_llama_methods"]) if scope else set()
            if (scope is None or scope["revision"] != revision or allowed.intersection(methods)
                    or not set(methods) <= set(METHODS)):
                raise ValueError("Policy revision or newly authorized methods differ")
            paths = []
            for job in plan["jobs"]:
                if job["family"] != "llama" or job["method"] not in methods:
                    continue
                name = job["id"]
                guard = scope["initial_legacy_launch_guards"][name]
                root = output / "jobs" / name
                info = root.lstat()
                if (not stat.S_ISDIR(info.st_mode) or info.st_uid != guard["uid"]
                        or info.st_ino != guard["inode"] or info.st_dev != guard["device"]
                        or stat.S_IMODE(info.st_mode) not in {0o500, 0o700} or any(root.iterdir())):
                    raise ValueError(f"Review deferred path and attempt history for {name}")
                paths.append(root)
            previous_path = output / "cutover" / f"execution-scope-revision-{revision}.json"
            if previous_path.exists() and read_json(previous_path) != scope:
                raise ValueError("Retained scope history differs")
            if not previous_path.exists():
                publish_json(previous_path, scope)
            for root in paths:
                root.chmod(0o700)
            new_scope = {**scope, "revision": revision + 1, "effective_at": utc(), "approval": approval,
                         "allowed_llama_methods": [name for name in METHODS if name in allowed or name in methods]}
            publish_json(output / SCOPE_FILE, new_scope)
            return new_scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    initial = actions.add_parser("install")
    initial.add_argument("predecessor")
    initial.add_argument("commit")
    initial.add_argument("methods", nargs="+", choices=METHODS)
    later = actions.add_parser("extend")
    later.add_argument("--revision", type=int, required=True)
    later.add_argument("--approval", required=True)
    later.add_argument("methods", nargs="+", choices=METHODS)
    args = parser.parse_args()
    scope = (install(args.campaign, args.predecessor, args.commit, args.methods) if args.action == "install"
             else extend(args.campaign, args.revision, args.methods, args.approval))
    print(json.dumps(scope, indent=2))


if __name__ == "__main__":
    main()
