"""Verify existing external ED readiness, web review and formal authorization records.

This module never creates approval records. Bounded preflight does not call it.
Like beauty_history_attention.formal.gate_records, records are distinct files
whose hashes and source bindings are checked before a formal request is written.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import stat


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def read_external(info, inputs):
    require(isinstance(info, dict), "missing external gate record identity")
    path = Path(info.get("path", ""))
    expected = info.get("sha256", "")
    require(path.is_absolute() and path.resolve() == path
            and re.fullmatch(r"[0-9a-f]{64}", expected), "invalid external gate path or digest")
    require(str(path) not in inputs, "gate roles require distinct external records")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "gate evidence must be a regular file")
        raw = stream.read()
    require(hashlib.sha256(raw).hexdigest() == expected, "external gate record changed")
    inputs[str(path)] = expected
    return raw


def formal_gate(snapshot, commit, gate_path=None, gate_sha256=None, *, required=False):
    """Return (status, runner_inputs); fail closed when required by actual submit.

    A dry-run with no supplied gate deliberately reports PENDING. A dry-run
    with invalid supplied evidence reports INVALID and cannot be submitted.
    The pipeline must invoke this again with required=True before computation.
    """
    snapshot = Path(snapshot)
    inputs = {}
    try:
        require(gate_path and gate_sha256, "implementation/web/formal authorization gate is pending")
        gate = json.loads(read_external({"path": str(gate_path), "sha256": gate_sha256}, inputs))
        binding = dict(source_commit=commit, source_manifest_sha256=sha(snapshot / "SOURCE.sha256"))
        require(re.fullmatch(r"[0-9a-f]{40}", commit) and snapshot.name == commit,
                "gate requires a commit-named source snapshot")
        require(gate.get("schema") == 1 and gate.get("experiment") == "LETTER-Beauty-LLaMA-ED"
                and all(gate.get(k) == v for k, v in binding.items()), "formal gate source binding differs")
        role_digests = {}
        for role, kind, success in (("implementation_ready", "IMPLEMENTATION_READY", "PRE_FORMAL_READY_PENDING_WEB_REVIEW"),
                                    ("web_second_review", "WEB_SECOND_REVIEW", "PASS"),
                                    ("formal_authorization", "USER_TASK_FORMAL_RUN", None)):
            info = gate.get(role)
            record = json.loads(read_external(info, inputs))
            require(record.get("kind") == kind and all(record.get(k) == v for k, v in binding.items()),
                    f"{role} does not cover the exact source snapshot")
            if success:
                require(record.get("status") == success, f"{role} is not approved")
            else:
                require(record.get("formal_run_authorized") is True,
                        "current user authorization does not permit formal execution")
                require(record.get("web_review_sha256") == role_digests["web_second_review"],
                        "formal authorization refers to a different web review")
            if role == "web_second_review":
                require(bool(record.get("reviewer")), "web second review has no reviewer")
                require(record.get("implementation_ready_sha256") == role_digests["implementation_ready"],
                        "web review refers to a different implementation readiness receipt")
            if role == "implementation_ready":
                proof = json.loads(read_external(record.get("preflight_receipt"), inputs))
                require(proof.get("status") == "PASS" and proof.get("scope") == "preflight"
                        and proof.get("prediction_binding", {}).get("commit") == commit,
                        "readiness lacks successful final preflight publication for this snapshot")
            # These are original review/user task texts, not generated approvals.
            if role != "implementation_ready":
                evidence = read_external(record.get("evidence"), inputs)
                require(evidence.strip(), f"{role} original evidence is empty")
            role_digests[role] = info["sha256"]
        return dict(status="PASS", **binding, gate_sha256=gate_sha256, records=role_digests), inputs
    except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        if required:
            raise ValueError(f"formal execution gate rejected: {error}") from error
        return dict(status="PENDING" if not gate_path and not gate_sha256 else "INVALID",
                    reason=str(error)), {}
