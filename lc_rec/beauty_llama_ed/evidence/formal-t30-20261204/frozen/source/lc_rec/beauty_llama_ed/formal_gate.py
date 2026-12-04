"""Verify deployment, preflight coverage and the operator's external approval records."""

import hashlib
import json
import os
from pathlib import Path
import re
import stat

from lc_rec.beauty_history_attention.identity import require, sha

RUN_ROOT = Path("/data/bwwu/lc-rec/beauty-llama-ed-20261203")
ED = "lc_rec/beauty_llama_ed/"
OLD_COMMIT = "d372569b26a377db598d5e6cdc9b57b195e1ca71"
OLD_MANIFEST_SHA = "7b1bebb70b6068ddfe02b01cde617c867760cfcbc7f87e5c1d522ab0401a803a"
OLD_GENERATION_SHA = "55a5eff8f135b4ac1e507f1eac1cb902c5f8433aaceedf4abdcad9547ba90acf"
OLD_COMPLETION_SHA = "cf290bf4026590c4be94f3efd079aab5b60e52d6bad4d8ef2f26236e48abff7a"
# Exhaustive exceptions for this reviewed budget/orchestration change. Every
# other exported member is compared, including cross-package and tool code.
CONTROL = {ED + name for name in (
    "formal_gate.py", "formal_budget.py", "formal_limits.json", "launch.py", "pipeline.py", "chain.py",
    "FORMAL.md", "README.md", "method_basis.md",
)}
CONTROL_REQUIRED = CONTROL - {ED + "FORMAL.md", ED + "README.md", ED + "method_basis.md"}


def read_external(info, inputs, directory):
    require(isinstance(info, dict), "missing external gate record identity")
    path = Path(info.get("path", ""))
    expected = info.get("sha256", "")
    require(path.parent == directory and path.resolve() == path
            and re.fullmatch(r"[0-9a-f]{64}", expected), "invalid external gate path or digest")
    require(str(path) not in inputs, "gate roles require distinct external records")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        require(stat.S_ISREG(metadata.st_mode) and metadata.st_uid == os.getuid()
                and not metadata.st_mode & 0o022, "gate evidence must be an owner-controlled regular file")
        raw = stream.read()
    require(hashlib.sha256(raw).hexdigest() == expected, "external gate record changed")
    inputs[str(path)] = expected
    return raw


def manifest_members(manifest):
    require(manifest.is_file() and not manifest.is_symlink(), "missing canonical source manifest")
    raw = manifest.read_bytes()
    entries = {}
    for line in raw.decode().splitlines():
        expected, name = line.split("  ", 1)
        relative = Path(name)
        require(relative.parts and relative.parts[0] == "lc_rec" and ".." not in relative.parts
                and str(relative) == name and name not in entries and re.fullmatch(r"[a-f0-9]{64}", expected),
                f"invalid/duplicate source member: {name}")
        entries[name] = expected
    require(entries, "empty source manifest")
    return entries, hashlib.sha256(raw).hexdigest()


def snapshot_files(snapshot):
    manifest = snapshot / "SOURCE.sha256"
    members, manifest_sha = manifest_members(manifest)
    for name, digest in members.items():
        file = snapshot / name
        require(file.resolve() == file and file.is_file() and sha(file) == digest, f"snapshot drift: {name}")
    actual = {str(path.relative_to(snapshot)) for path in snapshot.rglob("*")
              if not path.is_dir() or path.is_symlink()}
    require(actual == members.keys() | {"SOURCE.sha256"}, "unmanifested source snapshot members")
    return members, manifest_sha


def preflight_equivalence(snapshot, commit, members, manifest_sha):
    """Bind the original completed GPU generation to a byte-identical research payload."""
    require(snapshot == RUN_ROOT / "releases" / commit and re.fullmatch(r"[0-9a-f]{40}", commit),
            "formal gate requires the server's canonical commit deployment")
    original = RUN_ROOT / "releases" / OLD_COMMIT / "SOURCE.sha256"
    old_members, old_sha = manifest_members(original)
    require(old_sha == OLD_MANIFEST_SHA, "historical preflight source manifest differs")
    changed = sorted(name for name in old_members.keys() | members.keys()
                     if old_members.get(name) != members.get(name))
    require(CONTROL_REQUIRED <= members.keys() and set(changed) <= CONTROL,
            f"new preflight required for changed runtime dependencies: {sorted(set(changed) - CONTROL)}")
    generation = RUN_ROOT / "repair-final-r3" / "generation" / "final"
    proof = generation / "generation.json"
    completed = generation / "completion.json"
    require(sha(proof) == OLD_GENERATION_SHA and sha(completed) == OLD_COMPLETION_SHA,
            "original preflight proof bytes differ")
    receipt = json.loads(proof.read_bytes())
    completion = json.loads(completed.read_bytes())
    require(receipt.get("status") == "PASS" and receipt.get("scope") == "preflight"
            and receipt.get("prediction_binding", {}).get("commit") == OLD_COMMIT
            and receipt.get("assigned_users") == 12
            and completion["files"]["generation.json"]["sha256"] == OLD_GENERATION_SHA,
            "original preflight did not prove this research payload")
    return dict(source_commit=commit, source_manifest_sha256=manifest_sha, prior_commit=OLD_COMMIT,
                prior_manifest_sha256=old_sha, prior_generation_sha256=OLD_GENERATION_SHA,
                prior_completion_sha256=OLD_COMPLETION_SHA, proof_method="reuse-identical-research-payload",
                changed_control_files=changed, equal_other_members=len(set(members) - CONTROL),
                prior_assignment_users=12)


def formal_gate(snapshot, commit, gate_path=None, gate_sha256=None, *, output, gpu, required=False, source=None):
    """Return gate status and all hashed inputs. All production callers fail closed."""
    inputs = {}
    try:
        members, manifest_sha = source if source is not None else snapshot_files(snapshot)
        equivalence = preflight_equivalence(snapshot, commit, members, manifest_sha)
        require(gate_path and gate_sha256, "implementation/web/formal authorization records are pending")
        directory = RUN_ROOT / "authorizations" / commit / output.name
        require(Path(gate_path) == directory / "gate.json" and directory.resolve() == directory,
                "formal records must come from the server's canonical authorization directory")
        metadata = directory.stat()
        require(metadata.st_uid == os.getuid() and not metadata.st_mode & 0o077,
                "authorization directory must be private to its owner")
        gate = json.loads(read_external({"path": str(gate_path), "sha256": gate_sha256}, inputs, directory))
        binding = dict(source_commit=commit, source_manifest_sha256=manifest_sha)
        run = dict(formal_output=str(output), gpu_uuid=gpu)
        require(gate.get("schema") == 2 and gate.get("experiment") == "LETTER-Beauty-LLaMA-ED"
                and all(gate.get(k) == v for k, v in (binding | run).items()), "formal gate binding differs")
        role_digests = {}
        for role, kind, status in (
            ("implementation_ready", "IMPLEMENTATION_READY", "PRE_FORMAL_READY_PENDING_WEB_REVIEW"),
            ("web_second_review", "WEB_SECOND_REVIEW", "PASS"),
            ("formal_authorization", "USER_TASK_FORMAL_RUN", None),
        ):
            info = gate.get(role)
            record = json.loads(read_external(info, inputs, directory))
            require(record.get("kind") == kind and all(record.get(k) == v for k, v in binding.items()),
                    f"{role} does not cover the exact source snapshot")
            if status:
                require(record.get("status") == status, f"{role} is not approved")
            if role == "implementation_ready":
                require(record.get("preflight_equivalence") == equivalence,
                        "readiness does not match measured preflight equivalence")
            elif role == "web_second_review":
                require(bool(record.get("reviewer")) and
                        record.get("implementation_ready_sha256") == role_digests["implementation_ready"],
                        "web review has no reviewer or refers to different readiness evidence")
            else:
                require(record.get("formal_run_authorized") is True
                        and record.get("web_review_sha256") == role_digests["web_second_review"]
                        and all(record.get(k) == v for k, v in run.items()),
                        "user has not authorized this exact formal chain and review")
            if role != "implementation_ready":
                evidence = read_external(record.get("evidence"), inputs, directory)
                require(evidence.strip(), f"{role} original evidence is empty")
            role_digests[role] = info["sha256"]
        original = RUN_ROOT / "repair-final-r3" / "generation" / "final"
        inputs.update({str(RUN_ROOT / "releases" / OLD_COMMIT / "SOURCE.sha256"): OLD_MANIFEST_SHA,
                       str(original / "generation.json"): OLD_GENERATION_SHA,
                       str(original / "completion.json"): OLD_COMPLETION_SHA})
        return dict(status="PASS", **binding, **run, gate_sha256=gate_sha256, records=role_digests), inputs
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
        if required:
            raise ValueError(f"formal execution gate rejected: {error}") from error
        return dict(status="PENDING" if not gate_path and not gate_sha256 and
                    str(error).endswith("records are pending") else "INVALID", reason=str(error)), {}
