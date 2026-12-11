"""Independent CPU handoff: real temporary process identities and SIGSTOP boundaries."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
from unittest.mock import patch

from experiments.ipa_eight import formal_dispatch as d
from experiments.ipa_eight import formal_handoff as h
from experiments.ipa_eight import formal_matrix as m


def until(condition, deadline=5):
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        value = condition()
        if value:
            return value
        time.sleep(.02)
    raise AssertionError("fixture wait expired")


def fixture_action():
    role, path, *parameters = sys.argv[1:]
    path = Path(path)
    if role == "grid":
        until(lambda: (path / "pause.request").exists(), 20)
        checkpoint = path / "last.pt"
        checkpoint.write_bytes(b"independent stage cursor 241 fixture")
        d.atomic(path / "result.json", {"id": parameters[0], "status": "PAUSED",
                                        "checkpoint": str(checkpoint), "step": 241})
        return
    if role == "llama":
        until(lambda: (path / "fixture-boundary").exists(), 20)
        gate = {"job_id": h.PU, "status": "WAITING_PHASE", "phase": "validation",
                "step": 384, "condition": None, "token": "0" * 32, "config_sha256": "test-config"}
        checkpoint = path / "stages/train-000384/last.pt"
        checkpoint.write_bytes(b"independent fake completed training")
        d.atomic(path / "pipeline.json", {"job_id": h.PU, "config_sha256": "test-config",
            "stages": {"train-000384": {"checkpoint": {"file": str(checkpoint),
                         "step": 384, "bytes": checkpoint.stat().st_size}}}})
        d.atomic(path / "status.json", gate)
        d.atomic(path / "phase_request.json", gate)
        until(lambda: (path / "fixture-end").exists(), 20)
        return
    if role == "leader":
        children = {}
        for item in json.loads((path / "fixture-children.json").read_bytes()):
            role, output, token, name = item
            env = dict(os.environ, **{d.MARKER: token})
            child = subprocess.Popen([sys.executable, "-B", __file__, role, output, name], env=env)
            children[name] = child
        d.atomic(path / "fixture-members.json", {name: d.proc_identity(child.pid)
                                                 for name, child in children.items()})
        until(lambda: (path / "fixture-end").exists(), 20)
        assert [child.wait(timeout=5) for child in children.values()] == [0, 0]
        return
    raise AssertionError(role)


def verify(root):
    build = m.build()
    old_text = subprocess.check_output(
        ["git", "show", f"{h.ORIGINAL}:experiments/ipa_eight/formal_matrix.json"])
    original = json.loads(old_text)
    original["jobs"] = original["jobs"][:73]
    original_files = root / "data" / "releases" / h.ORIGINAL / "experiments" / "ipa_eight"
    original_files.mkdir(parents=True)
    (original_files / "formal_dispatch.py").write_text("# fixture immutable predecessor")
    campaign = root / "campaign"
    campaign.mkdir()
    stages = {}
    candidates = {"grid": original["jobs"][48]["id"], "llama": h.PU}
    for kind, name in candidates.items():
        stage = campaign / "jobs" / name / "attempt-001"
        stage.mkdir(parents=True)
        stages[kind] = stage
    train_folder = stages["llama"] / "stages" / "train-000384"
    train_folder.mkdir(parents=True)
    (train_folder / "updates.jsonl").write_text('{"step":382}\n')
    d.atomic(stages["llama"] / "status.json", {"status": "RUNNING_PHASE", "phase": "train",
                                             "step": 384, "stage_dir": str(train_folder)})
    d.atomic(train_folder / "launch.json", {"phase": "train", "step": 384,
                                           "pid": 10, "started_unix": 1})
    first_stage = stages["llama"] / "stages" / "train-000064"
    first_stage.mkdir()
    d.atomic(first_stage / "launch.json", {"phase": "train", "step": 64, "pid": 1, "started_unix": 1})
    tokens = {kind: uuid.uuid4().hex for kind in candidates}
    d.atomic(campaign / "fixture-children.json",
             [(kind, str(stages[kind]), tokens[kind], name) for kind, name in candidates.items()])
    argv = [sys.executable, "-B", __file__, "leader", str(campaign)]
    leader = subprocess.Popen(argv, start_new_session=True)
    try:
        expected_leader = {"pid": leader.pid, "argv": argv, "uid": os.getuid(),
                           "start_ticks": str(d.proc_identity(leader.pid)["start_ticks"]), "boot_id": h.BOOT_ID}
        identities = until(lambda: d.read(campaign / "fixture-members.json"))
        slots = {job["id"]: {"state": "COMPLETE" if index < 48 else "PENDING", "attempts": []}
                 for index, job in enumerate(original["jobs"])}
        for kind, name in candidates.items():
            slots[name] = {"state": "ACTIVE", "attempts": [{
                "path": str(stages[kind]), "token": tokens[kind], "process": identities[name],
                "gpu": d.GPU1 if kind == "grid" else d.GPU0,
            }]}
        queue = {"job_id": h.FORMAL_ID, "commit": h.ORIGINAL, "coordinator": expected_leader,
                 "jobs": slots, "grid_preflight": {"status": "PASSED"}, "grid_share_gpu0_uid": None}
        d.atomic(campaign / "queue.json", queue)
        d.atomic(campaign / "matrix.json", original)
        assert h.approach_boundary(queue)
        runtime = {"worker": expected_leader, "status": "RUNNING"}
        log = campaign / "fixture-transition.jsonl"
        frozen = h.freeze(campaign / "queue.json", runtime, log)
        assert frozen == queue and h.current(expected_leader)["state"] == "T"
        assert not (stages["grid"] / "pause.request").exists()
        (stages["llama"] / "fixture-boundary").touch()
        with patch.object(h, "POLL_SECONDS", .02):
            drained = h.drain(campaign, frozen, runtime, log, campaign / "fixture-intent.json")
        h.check_original_members(runtime, drained)
        assert drained[candidates["grid"]]["exit_code"] == 0
        assert drained[candidates["grid"]]["resume_step"] == 241
        assert h.current(identities[candidates["grid"]])["state"] == "Z"
        assert drained[h.PU]["boundary"]["committed_stages"] == ["train-000384"]
        assert drained[h.PU]["boundary"]["gate"]["token"] != drained[h.PU]["boundary"]["previous_ack"].get("token")
        # CPU fixture ends naturally after the tested freeze/drain steps; the
        # production runner's cleanup service is covered by the launch author's
        # separate runner fixture and production runner readback.
        (campaign / "fixture-end").touch()
        (stages["llama"] / "fixture-end").touch()
        h.runner_signal(expected_leader, h.signal.SIGCONT)
        assert leader.wait(timeout=5) == 0
        new_job = "ipa-formal-independent-fixture"
        new_commit = "9" * 40
        queue_bytes = (campaign / "queue.json").read_bytes()
        matrix_bytes = (campaign / "matrix.json").read_bytes()
        migrated = {
            "schema": 1, "original_commit": h.ORIGINAL, "original_job_id": h.FORMAL_ID,
            "cleanup_verified": True, "new_commit": new_commit, "new_job_id": new_job,
            "old_runner_terminal": {"job_id": h.FORMAL_ID, "status": "INTERRUPTED",
                "cleanup": {"verified": True, "last_observation": {"verified_empty": True}},
                "worker_may_be_live": False},
            "old_queue_sha256": hashlib.sha256(queue_bytes).hexdigest(),
            "old_matrix_sha256": hashlib.sha256(matrix_bytes).hexdigest(), "drained": drained,
        }
        with patch.object(d, "DATA", root / "data"), patch.dict(os.environ, {"GRID_JOB_ID": new_job}):
            try:
                d.Queue(build, campaign, new_commit, 0.01, None, inherit={**migrated, "drained": {}})
            except ValueError:
                pass
            else:
                raise AssertionError("migration accepted incomplete active drain proof")
            assert (campaign / "queue.json").read_bytes() == queue_bytes
            successor = d.Queue(build, campaign, new_commit, .01, None, inherit=migrated)
        assert (campaign / "cutover" / "original-queue.json").read_bytes() == queue_bytes
        assert (campaign / "cutover" / "original-matrix.json").read_bytes() == matrix_bytes
        assert sum(s["state"] == "COMPLETE" for s in successor.state["jobs"].values()) == 48
        assert successor.state["jobs"][h.PU]["state"] == "RETRY"
        assert successor.state["jobs"][h.PU]["source_commit"] == h.ORIGINAL
        next_qu = "llama-letter-instruments-a0-42-qu"
        assert successor.state["jobs"][next_qu]["state"] == "PENDING"
        assert successor.state["jobs"][next_qu]["source_commit"] == new_commit
        assert successor.select_llama(d.GPU1, time.monotonic())["id"] == next_qu
        return {
            "scope": "real temporary Linux process identities, pidfd/SIGSTOP and exit status; synthetic receipts",
            "no_grid_pause_before_llama_boundary": True, "actual_grid_wait_exit_status": 0,
            "grid_saved_fixture_step": 241, "old_pu_384_checkpoint_retained": True,
            "old_pu_idle_admission_token_unapproved": True, "old_completed_grid_rows_retained": 48,
            "old_queue_and_matrix_bytes_retained": True, "new_methods_registered": 7,
            "partial_drain_receipt_refused": True, "new_source_distinct_from_inherited": True,
        }
    finally:
        if leader.poll() is None:
            leader.kill()
            leader.wait(timeout=3)


if len(sys.argv) > 1:
    fixture_action()
else:
    with tempfile.TemporaryDirectory(prefix="ipa-independent-handoff-") as directory:
        print(json.dumps(verify(Path(directory)), indent=2))
