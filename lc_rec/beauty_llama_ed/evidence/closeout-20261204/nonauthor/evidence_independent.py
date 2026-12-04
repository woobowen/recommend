"""Audit original preflight publication and compare frozen source tar members."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import zipfile

BASELINE = "d372569b26a377db598d5e6cdc9b57b195e1ca71"
OLD_CORE = Path("/home/addaswsw/recommend/LETTER_Beauty_LLaMA_ED_core_review_20261204.zip")
ROOT = Path("/home/addaswsw/recommend-worktrees/shuffle-v2")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode_request(request):
    return json.dumps(request, separators=(",", ":"), sort_keys=True).encode()


def zip_join(artifact):
    def read(name):
        return json.loads(artifact.read(name))
    return read


def check_historical_proof(artifact, live):
    read = zip_join(artifact)
    spec = read("results/generation/generation-spec.json")
    prefix = "results/generation/final/"
    completion = read(prefix + "completion.json")
    original = read(prefix + "generation.json")
    request = read("evidence/final/runner/request.json")
    runner = read("evidence/final/runner/readback.json")
    phases = read("evidence/final/preflight-complete.json")
    assert original["prediction_binding"] == spec["binding"]
    assert original["prediction_binding"]["commit"] == Path(request["cwd"]).name == phases["execution_commit"] == BASELINE
    assert original["status"] == phases["status"] == "PASS"
    assert original["scope"] == "preflight" and phases["scope"] == "bounded final preflight"
    assert original["assigned_users"] == len(spec["assignment"]) == 12
    assert not phases["formal_run_started"]
    assert completion["spec_sha256"] == sha(artifact.read("results/generation/generation-spec.json"))
    assert completion["runtime_sha256"] == sha(artifact.read("results/generation/generation-runtime.json"))
    for name, record in completion["files"].items():
        actual = artifact.read(prefix + name)
        assert record == {"bytes": len(actual), "sha256": sha(actual)}
    actual_request = artifact.read("evidence/final/runner/request.json")
    assert runner["request_sha256"] == sha(encode_request(request))
    assert live["request_sha256"] == runner["request_sha256"]
    for key in ("status", "exit_code", "supervisor_alive", "worker_alive", "workgroup_live", "cleanup_verified",
                "started_at", "ended_at", "job_id"):
        assert live[key] == runner[key]
    assert runner["status"] == "SUCCEEDED" and runner["exit_code"] == 0
    assert runner["cleanup_verified"] and not any(runner[k] for k in ("supervisor_alive", "worker_alive", "workgroup_live"))
    assert all(phase["exit_code"] == 0 and phase["job_id"] == runner["job_id"] for phase in phases["phases"])
    assert [phase["phase"] for phase in phases["phases"]] == [
        "train1", "train2", "generate1", "generate2", "metrics", "heldout", "selected-state"
    ]
    length = (datetime.fromisoformat(runner["ended_at"]) - datetime.fromisoformat(runner["started_at"])).total_seconds()
    metrics = read("results/metrics/summary.json")
    assert metrics["prediction_binding"] == spec["binding"]
    return {
        "generation_receipt_sha256": sha(artifact.read(prefix + "generation.json")),
        "generation_completion_sha256": sha(artifact.read(prefix + "completion.json")),
        "all_generation_completion_members": len(completion["files"]),
        "preflight_7_phase_receipt_sha256": sha(artifact.read("evidence/final/preflight-complete.json")),
        "runner_request_sha256": runner["request_sha256"],
        "runner_request_file_sha256": sha(actual_request),
        "runner_capture_version": request["capture_version"],
        "runner_source_cwd": request["cwd"],
        "runner_wall_seconds": length,
        "research_scope": original["scope"],
        "execution_commit": BASELINE,
        "build_manifest_sha256": next(item["sha256"] for item in request["inputs"]
                                     if item["path"].endswith("/SOURCE.sha256")),
    }


def inspect_tar(path):
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        names = [entry.name for entry in members]
        assert len(names) == len(set(names))
        assert all(entry.isfile() and not PurePosixPath(entry.name).is_absolute() and
                   ".." not in PurePosixPath(entry.name).parts for entry in members)
        manifest = archive.extractfile("SOURCE.sha256").read()
        values = {}
        for line in manifest.decode().splitlines():
            value, name = line.split("  ", 1)
            assert re.fullmatch("[0-9a-f]{64}", value) and name not in values
            assert sha(archive.extractfile(name).read()) == value
            values[name] = value
        assert set(names) == {"SOURCE.sha256", *values}
        return values, sha(manifest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("live", type=Path, help="separate read-only query of the exact historical runner job")
    ap.add_argument("--snapshots", type=Path)
    ap.add_argument("--commit", default=BASELINE)
    ap.add_argument("--changes", nargs="*", default=None, help="explicit non-research paths allowed to change")
    args = ap.parse_args()
    core_sha = sha(OLD_CORE.read_bytes())
    assert core_sha == "c494c0e43dd6deae450508ca4b547e77ac900cc9f19b7eebfa5696fccdbb007d"
    with zipfile.ZipFile(OLD_CORE) as archive:
        old = check_historical_proof(archive, json.loads(args.live.read_bytes()))
    report = {"old_core_sha256": core_sha, "old_preflight": old}
    if args.snapshots:
        sets = {}
        for commit in dict.fromkeys((BASELINE, args.commit)):
            path = args.snapshots / (commit + ".tgz")
            if not path.exists():
                subprocess.run(["python3", "lc_rec/beauty_llama_ed/tools/export_snapshot.py", commit, str(path)],
                               cwd=ROOT, check=True, capture_output=True)
            sets[commit] = inspect_tar(path)
        base, base_sha = sets[BASELINE]
        assert base_sha == old["build_manifest_sha256"]
        new, new_sha = sets[args.commit]
        delta = {name for name in base.keys() | new.keys() if base.get(name) != new.get(name)}
        if args.changes is not None:
            assert delta == set(args.changes), (sorted(delta), sorted(args.changes))
        report["current_source"] = {
            "commit": args.commit, "current_manifest_sha256": new_sha,
            "baseline_manifest_sha256": base_sha, "changed_export_members": sorted(delta),
            "identical_old_to_new_members": len(set(base) - delta), "verified_export_members": len(new),
            "unexpected_change_check": args.changes is not None,
        }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
