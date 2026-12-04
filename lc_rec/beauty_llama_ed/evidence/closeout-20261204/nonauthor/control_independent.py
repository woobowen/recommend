"""Independently exercise production gate and cumulative budget in isolated CPU fixtures."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

from lc_rec.beauty_llama_ed import formal_budget as budget
from lc_rec.beauty_llama_ed import formal_gate as gate

ROOT = Path.cwd()
OLD_CORE = Path("/home/addaswsw/recommend/LETTER_Beauty_LLaMA_ED_core_review_20261204.zip")
ED = Path("lc_rec/beauty_llama_ed")
EXPECTED = {
    "train_seconds": 216000, "generation_seconds": 172800, "metrics_seconds": 600,
    "comparison_seconds": 600, "train_job_seconds": 219600, "evaluation_job_seconds": 176400,
    "chain_seconds": 396000, "minimum_free_bytes": 28 * 1024**3, "stop_below_bytes": 8 * 1024**3,
    "monitor_seconds": 900,
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def stamp(seconds):
    return (datetime(2026, 12, 4, tzinfo=timezone.utc) + timedelta(seconds=seconds)).isoformat()


def write_json(path, obj):
    path.write_bytes((json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode())


def must_fail(call, pattern):
    try:
        call()
    except ValueError as error:
        assert pattern in str(error), str(error)
        return str(error)
    raise AssertionError(f"negative control accepted: {pattern}")


def audit_budgets(tmp):
    data = budget.limits_at(ED / "formal_limits.json")
    assert {k: data[k] for k in EXPECTED} == EXPECTED
    base = tmp / "budget"
    base.mkdir()
    output = base / "formal-budget-fixture"
    output.mkdir()
    jobs = base / "jobs"
    jobs.mkdir()
    commit = "f" * 40
    statuses = {}

    def make_stage(name, attempt, start, end, phases=(), *, terminal="FAILED"):
        folder = jobs / budget.job_id(output, name, attempt)
        folder.mkdir()
        spec = dict(job_id=folder.name, capture_version=commit, argv=["fixture", "--output", str(output)])
        write_json(folder / "request.json", spec)
        digest = sha((folder / "request.json").read_bytes().rstrip(b"\n"))
        statuses[folder] = dict(job_id=folder.name, status=terminal, cleanup_verified=True, supervisor_alive=False,
                                workgroup_live=False, worker_alive=False, request_sha256=digest,
                                started_at=stamp(start), ended_at=stamp(end))
        if phases:
            product = output / f"pipeline-{name}-attempt-{attempt}"
            product.mkdir()
            for module, offset, elapsed in phases:
                record = {"utc": (datetime.fromisoformat(stamp(start + offset))).timestamp(), "job_id": folder.name}
                if elapsed is not None:
                    record["elapsed"] = elapsed
                write_json(product / f"{module}.json", record)
        return folder

    def account(name, attempt):
        return budget.account(name, attempt, output, data, jobs=jobs, query=statuses.__getitem__, commit=commit)

    first_train = account("train", 1)
    first_eval = account("evaluation", 1)
    assert first_train["timeout_seconds"] == 219600 and first_train["phase_seconds"] == {"train": 216000}
    assert first_eval["timeout_seconds"] == 176400 and first_eval["phase_seconds"] == {
        "generate": 172800, "independent_metrics": 600, "comparisons": 600
    }
    assert first_eval["cpu_reserve_seconds"] == 1200
    t = make_stage("train", 1, 0, 3610.2, [("train", 1., 3600.001)])
    retrain = account("train", 2)
    assert retrain["timeout_seconds"] == 215989
    assert retrain["phase_seconds"]["train"] == 212399
    statuses[t]["worker_alive"] = True
    nonclean = must_fail(lambda: account("train", 2), "terminal process group is unverified")
    statuses[t]["worker_alive"] = False
    make_stage("train", 2, 4000, 4100, [("train", 1., None)], terminal="SUCCEEDED")
    e = make_stage("evaluation", 1, 5000, 6000, [("generate", 15., 950.), ("independent_metrics", 975., None)])
    retry = account("evaluation", 2)
    assert retry["timeout_seconds"] == 175400
    assert retry["phase_seconds"] == {"generate": 171850, "independent_metrics": 575, "comparisons": 600}
    assert retry["cpu_reserve_seconds"] == 1175
    assert abs(retry["prior_stage_wall_seconds"]["train"] - 3710.2) < 1e-6
    assert retry["prior_stage_wall_seconds"]["evaluation"] == 1000.0
    statuses[e]["ended_at"] = stamp(5000 + 176400 - 1170)
    insufficient = must_fail(lambda: account("evaluation", 2), "budget exhausted or insufficient")
    no_train_after_eval = must_fail(lambda: account("train", 3), "cannot restart training after evaluation")
    return {"approved_limits": EXPECTED, "first_train": first_train, "first_evaluation": first_eval,
            "retry_train": retrain, "retry_evaluation": retry, "unclean_terminal_rejected": nonclean,
            "cumulative_cap_exhaustion_rejected": insufficient, "train_after_eval_rejected": no_train_after_eval}


def audit_gate(tmp):
    formal = tmp / "entirely-isolated-server"
    formal.mkdir()
    exec_commit = "e" * 40
    snap = formal / "releases" / exec_commit
    old = formal / "releases" / gate.OLD_COMMIT
    fixture_documents = {
        str(ED / "model.py"): b"research payload byte identity fixture\n",
        str(ED / "config.json"): b"config fixture\n",
    }
    old_members = fixture_documents | {str(ED / "pipeline.py"): b"former control fixture\n"}
    new_members = fixture_documents | {name: b"approved control fixture\n" for name in gate.CONTROL_REQUIRED}

    def write_snapshot(root, members):
        for name, raw in sorted(members.items()):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        manifest = root / "SOURCE.sha256"
        manifest.write_text("".join(f"{sha(raw)}  {name}\n" for name, raw in sorted(members.items())))
        return sha(manifest.read_bytes())

    old_manifest = write_snapshot(old, old_members)
    snapshot_sha = write_snapshot(snap, new_members)
    final = formal / "repair-final-r3/generation/final"
    final.mkdir(parents=True)
    with zipfile.ZipFile(OLD_CORE) as core:
        for member in ("generation.json", "completion.json"):
            (final / member).write_bytes(core.read("results/generation/final/" + member))

    # Test relocation and source baseline SHA only. Original generation receipt hashes and complete gate logic are unchanged.
    gate.RUN_ROOT = formal
    gate.OLD_MANIFEST_SHA = old_manifest
    output = formal / "formal-gate-fixture"
    gpu = "ISOLATED-NO-GPU"
    auth = formal / "authorizations" / exec_commit / output.name
    auth.mkdir(parents=True, mode=0o700)
    binding = {"source_commit": exec_commit, "source_manifest_sha256": snapshot_sha}
    run = {"formal_output": str(output), "gpu_uuid": gpu}
    proof = gate.preflight_equivalence(snap, exec_commit, *gate.snapshot_files(snap))

    def record(name, document):
        path = auth / name
        if isinstance(document, bytes):
            path.write_bytes(document)
        else:
            write_json(path, document)
        return {"path": str(path), "sha256": sha(path.read_bytes())}

    original_web = record("web.original.txt", b"Isolated positive test text for web role.\n")
    original_user = record("user.original.txt", b"Isolated positive test text for user role.\n")
    ready = record("ready.json", binding | {"kind": "IMPLEMENTATION_READY",
                                            "status": "PRE_FORMAL_READY_PENDING_WEB_REVIEW",
                                            "preflight_equivalence": proof})
    review_record = binding | {"kind": "WEB_SECOND_REVIEW", "status": "PASS", "reviewer": "isolated fixture",
                              "implementation_ready_sha256": ready["sha256"], "evidence": original_web}
    web = record("review.json", review_record)
    auth_record = binding | run | {"kind": "USER_TASK_FORMAL_RUN", "formal_run_authorized": True,
                                  "web_review_sha256": web["sha256"], "evidence": original_user}
    user = record("authorization.json", auth_record)
    envelope = binding | run | {"schema": 2, "experiment": "LETTER-Beauty-LLaMA-ED", "implementation_ready": ready,
                                 "web_second_review": web, "formal_authorization": user}
    active = record("gate.json", envelope)

    def call(active=active, *, required=True, gpu=gpu):
        return gate.formal_gate(snap, exec_commit, Path(active["path"]), active["sha256"],
                                output=output, gpu=gpu, required=required)

    passed, inputs = call()
    assert passed["status"] == "PASS" and len(inputs) == 9
    assert set(passed["records"]) == {"implementation_ready", "web_second_review", "formal_authorization"}
    wrong_gpu = must_fail(lambda: call(gpu="DIFFERENT-NO-GPU"), "formal gate binding differs")
    deferred, items = gate.formal_gate(snap, exec_commit, output=output, gpu=gpu)
    assert deferred["status"] == "PENDING" and not items
    missing_gate = must_fail(lambda: gate.formal_gate(snap, exec_commit, output=output, gpu=gpu, required=True),
                             "authorization records are pending")
    missing_roles = {}
    for role in ("web_second_review", "formal_authorization"):
        stripped = record("gate.json", {k: v for k, v in envelope.items() if k != role})
        missing_roles[role] = must_fail(lambda: call(stripped), "missing external gate record identity")
    bad_review = record("review.json", review_record | {"implementation_ready_sha256": "f" * 64})
    wrong_web = must_fail(lambda: call(record("gate.json", envelope | {"web_second_review": bad_review})),
                          "different readiness evidence")
    record("review.json", review_record)
    reject_user = record("authorization.json", auth_record | {"formal_run_authorized": False})
    no_auth = must_fail(lambda: call(record("gate.json", envelope | {"formal_authorization": reject_user})),
                        "user has not authorized")
    record("authorization.json", auth_record)
    record("gate.json", envelope)
    proof_file = final / "generation.json"
    original = proof_file.read_bytes()
    proof_file.write_bytes(original + b" ")
    changed_proof = must_fail(call, "original preflight proof bytes differ")
    proof_file.write_bytes(original)
    model = snap / ED / "model.py"
    model.write_bytes(b"unexpected model change\n")
    unjournaled = must_fail(call, "snapshot drift")
    changed = new_members | {str(ED / "model.py"): model.read_bytes()}
    write_snapshot(snap, changed)
    new_manifest = must_fail(call, "new preflight required")
    write_snapshot(snap, new_members)
    assert call()[0]["status"] == "PASS"
    return {"isolated_production_gate_positive": passed, "missing_required_gate": missing_gate,
            "missing_roles": missing_roles, "wrong_review": wrong_web, "user_did_not_authorize": no_auth,
            "wrong_gpu": wrong_gpu, "historical_receipt_changed": changed_proof,
            "tampered_payload": unjournaled, "changed_manifest_research_member": new_manifest,
            "default_pending": deferred}


def main():
    with tempfile.TemporaryDirectory(prefix="letter-independent-control-fixture-") as folder:
        root = Path(folder)
        results = {"budget": audit_budgets(root), "gate": audit_gate(root), "formal_submissions": 0}
        print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
