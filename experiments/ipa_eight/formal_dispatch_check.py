"""Exercise durable worker claims and cleanup with real CPU subprocesses and simulated GPU input."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import Mock, patch

from . import formal_dispatch as dispatch
from .formal_matrix import build

COMMIT = "acbd1234" * 5
WORKER = """
import json
from pathlib import Path
import sys
out = Path(sys.argv[1])
job = json.loads((out / 'job.json').read_text())
(out / 'progress.json').write_text(json.dumps({'scope': 'fixture', 'step': 0}))
(out / 'result.json').write_text(json.dumps({'id':job['id'], 'status':'COMPLETE'}))
"""


def check_admission(root):
    root.mkdir()
    plan = build()
    queue = dispatch.Queue(plan, root, COMMIT, 0.05, None)
    queue.host_available_bytes = 120 * dispatch.GIB
    starts = []
    now = 120
    for device in queue.devices.values():
        device.observed = {"free": 24084}
        device.quiet_since = 0

    def launch(job, gpu, started):
        name = job["id"]
        path = root / name
        path.mkdir()
        queue.state["jobs"][name]["state"] = "ACTIVE"
        child = dispatch.Child(job, gpu, path, Mock(pid=123), {}, name, started)
        queue.children[name] = child
        starts.append((job["family"], job["method"], gpu))
        return child

    def mark_train_started(child):
        path = child.out / "stages" / "train-000064"
        path.mkdir(parents=True)
        dispatch.atomic(path / "launch.json", {"job_id": child.job["id"], "gpu": child.device,
                                             "phase": "train", "step": 64, "pid": child.pid,
                                             "started_unix": time.time()})
        queue.note_first_start(child, queue.state["jobs"][child.job["id"]])

    gpu0, gpu1 = dispatch.DEVICES
    with patch.object(queue, "launch", side_effect=launch):
        queue.admit(gpu0, now, under_lease=True)
        assert starts == [("llama", "PU", gpu0)]
        assert queue.select_llama(gpu1, now) is None, "wrapper claim is not a train launch"
        pu, = queue.on_gpu(gpu0, "llama")
        mark_train_started(pu)
        one, two = plan["jobs"][:2]
        first = launch(one, gpu1, now)
        second = launch(two, gpu1, now)
        queue.devices[gpu1].observed["free"] = 20000
        queue.admit(gpu1, now, under_lease=True)
        assert second.pause_reason == "reserve_gpu_for_llama_start" and first.pause_reason is None
        assert not queue.on_gpu(gpu1, "llama") and queue.select_llama(gpu1, now)["method"] == "QU"
        queue.admit(gpu1, now + 1, under_lease=True)
        assert first.pause_reason is None
        queue.children.pop(second.job["id"])
        queue.state["jobs"][second.job["id"]]["state"] = "COMPLETE"
        gpu1_state = queue.devices[gpu1]
        gpu1_state.observed["free"] = 22842
        gpu1_state.owned[first.job["id"]] = 1242
        queue.admit(gpu1, now + 2, under_lease=True)
        qu, = queue.on_gpu(gpu1, "llama")
        assert starts[-1] == ("llama", "QU", gpu1)
        mark_train_started(qu)
        assert queue.select_llama(gpu1, now)["method"] == "Beam-QU"
        before = list(starts)
        queue.admit(gpu1, now + 3, under_lease=True)
        assert starts == before, "phase gap cannot release the QU slot or backfill"
        request = {"job_id": qu.job["id"], "phase": "train",
                   "min_free_mib": dispatch.MIN_FREE_MIB["train"], "token": "a" * 32}
        dispatch.atomic(qu.out / "phase_request.json", request)
        queue.admit(gpu1, now + 4, under_lease=True)
        assert dispatch.read(qu.out / "phase_admit.json")["token"] == request["token"]
        gpu1_state.observed["free"] = 2972
        gpu1_state.owned[qu.job["id"]] = 19840
        queue.admit(gpu1, now + 5, under_lease=True)
        assert len(queue.on_gpu(gpu1, "grid")) == 2
        queue.admit(gpu1, now + 6, under_lease=True)
        assert len(queue.on_gpu(gpu1, "grid")) == 2
        dispatch.atomic(qu.out / "phase_request.json", {
            **request, "phase": "validation", "min_free_mib": 22700, "token": "b" * 32,
        })
        gpu1_state.owned.pop(qu.job["id"])
        gpu1_state.observed["free"] = 21600
        queue.admit(gpu1, now + 7, under_lease=True)
        assert sum(item.pause_reason is not None for item in queue.on_gpu(gpu1, "grid")) == 1
        assert queue.on_gpu(gpu1, "llama") == [qu]
        queue.children.pop(pu.job["id"])
        queue.state["jobs"][pu.job["id"]]["state"] = "COMPLETE"
        queue.admit(gpu0, now + 8, under_lease=True)
        assert starts[-1] == ("llama", "Beam-QU", gpu0)
    return starts


def check_inheritance(root):
    root.mkdir()
    old_commit = "a" * 40
    plan = build()
    original = {"schema": 1, "budgets": {"updates": 43584, "windows": 692736, "candidates": 6942720},
                "jobs": plan["jobs"][:73]}
    old_job = "ipa-formal-original-fixture"
    old = {"schema": 1, "commit": old_commit, "job_id": old_job, "grid_share_gpu0_uid": None,
           "grid_preflight": {"status": "PASSED"}, "jobs": {
               job["id"]: {"state": "COMPLETE", "attempts": []} for job in original["jobs"]
           }}
    paused = original["jobs"][71]["id"]
    pu = original["jobs"][72]["id"]
    paused_path = root / "jobs" / paused / "attempt-001"
    pu_path = root / "jobs" / pu / "attempt-001"
    for name, path, gpu in ((paused, paused_path, dispatch.GPU1), (pu, pu_path, dispatch.GPU0)):
        path.mkdir(parents=True)
        old["jobs"][name] = {"state": "ACTIVE", "attempts": [
            {"token": "test-worker-" + name, "gpu": gpu, "path": str(path)}],
        }
    checkpoint = paused_path / "last.pt"
    checkpoint.write_bytes(b"Fixture checkpoint, no tensor")
    dispatch.atomic(paused_path / "result.json",
                    {"id": paused, "status": "PAUSED", "step": 263, "checkpoint": str(checkpoint)})
    gate = {"job_id": pu, "token": "validation-token", "config_sha256": "digest",
            "phase": "validation", "step": 384, "condition": None}
    dispatch.atomic(pu_path / "phase_request.json", gate)
    dispatch.atomic(pu_path / "status.json", {**gate, "status": "WAITING_PHASE"})
    dispatch.atomic(pu_path / "pipeline.json",
                    {"job_id": pu, "config_sha256": "digest", "stages": {"train-000384": {}}})
    first = pu_path / "stages" / "train-000064"
    first.mkdir(parents=True)
    dispatch.atomic(first / "launch.json", {"phase": "train", "step": 64, "pid": 123,
                                           "started_unix": 123.4})
    dispatch.atomic(root / "queue.json", old)
    dispatch.atomic(root / "matrix.json", original)
    old_queue_bytes = (root / "queue.json").read_bytes()
    old_matrix_bytes = (root / "matrix.json").read_bytes()
    new_job = "ipa-formal-expanded-fixture"
    receipt = {"schema": 1, "original_commit": old_commit, "original_job_id": old_job,
               "new_job_id": new_job, "new_commit": COMMIT,
               "old_runner_terminal": {
                   "job_id": old_job, "status": "INTERRUPTED", "worker_may_be_live": False,
                   "cleanup": {"verified": True, "last_observation": {"verified_empty": True}},
               },
               "cleanup_verified": True, "old_queue_sha256": hashlib.sha256(old_queue_bytes).hexdigest(),
               "old_matrix_sha256": hashlib.sha256(old_matrix_bytes).hexdigest(), "drained": {
                   paused: {"state": "RETRY", "exit_code": 0, "reason": "cooperative"},
                   pu: {"state": "RETRY", "exit_code": None, "reason": "natural_boundary"},
               }}
    release = root / "releases" / old_commit
    release.parent.mkdir()
    release.symlink_to(dispatch.HERE.parents[1], target_is_directory=True)
    with patch.object(dispatch, "DATA", root):
        with (patch.object(dispatch, "marked_members", return_value=[]),
              patch.dict(os.environ, {"GRID_JOB_ID": new_job})):
            queue = dispatch.Queue(plan, root, COMMIT, 0.1, None, inherit=receipt)
    assert (root / "cutover" / "original-queue.json").read_bytes() == old_queue_bytes
    assert (root / "cutover" / "original-matrix.json").read_bytes() == old_matrix_bytes
    assert len(queue.state["jobs"]) == 80
    assert queue.select_llama(dispatch.GPU0, time.monotonic())["id"] == pu
    assert queue.select_llama(dispatch.GPU1, time.monotonic())["method"] == "QU"
    assert queue.state["jobs"][paused]["source_commit"] == old_commit
    assert queue.state["jobs"][pu]["source_commit"] == old_commit
    return {"preserved": 73, "new": 7, "inherited_idle_llama_gate": True,
            "inherited_paused_grid_checkpoint": True}


def check_recovery(root):
    root.mkdir()
    plan = build()
    prior_job = "ipa-formal-recovery-fixture-prior"
    job = plan["jobs"][0]
    name = job["id"]
    attempt = root / "jobs" / name / "attempt-001"
    attempt.mkdir(parents=True)
    (attempt / "last.pt").write_bytes(b"Fixture checkpoint for recovery")
    runner = root / prior_job
    runner.mkdir()
    with patch.dict(os.environ, {"GRID_JOB_ID": prior_job}):
        original = dispatch.Queue(plan, root, COMMIT, 0.1, None)
    original.state["jobs"][name].update(state="ACTIVE", attempts=[
        {"path": str(attempt), "token": "fixture-token-recover", "gpu": dispatch.GPU1},
    ])
    original.state["grid_preflight"]["status"] = "PASSED"
    original.persist()
    prior_bytes = (root / "queue.json").read_bytes()
    dispatch.atomic(runner / "request.json", {"job_id": prior_job, "capture_version": COMMIT})
    dispatch.atomic(runner / "status.json", {"worker_may_be_live": True, "cleanup": {"verified": False}})
    try:
        dispatch.Queue(plan, root, COMMIT, 0.1, None, recover=runner)
    except ValueError:
        pass
    else:
        raise AssertionError("Unverified runner workgroup allowed a second campaign owner")
    assert (root / "queue.json").read_bytes() == prior_bytes
    dispatch.atomic(runner / "status.json", {
        "worker_may_be_live": False,
        "cleanup": {"verified": True, "last_observation": {"verified_empty": True}},
    })
    with patch.dict(os.environ, {"GRID_JOB_ID": "ipa-formal-recovery-fixture-next"}):
        recovered = dispatch.Queue(plan, root, COMMIT, 0.1, None, recover=runner)
    status = recovered.state["jobs"][name]
    assert status["state"] == "RETRY" and status["resume_from"] == str(attempt)
    assert len(status["attempts"]) == 1 and status["attempts"][0]["recovery_observation"]["exit_code"] is None
    assert Path(recovered.state["recovery"]["snapshot"]).read_bytes() == prior_bytes
    failed = root / "jobs" / name / "attempt-002"
    failed.mkdir()
    (failed / "updates.jsonl").write_text('{"fixture": true}\n')
    assert recovered.retry_point(job, {"path": str(failed), "resume_from": str(attempt)}) == (
        True, str(attempt), True,
    )
    assert recovered.retry_point(job, {"path": str(failed), "resume_from": None}) == (
        False, None, True,
    )
    return {"unverified_cleanup_refused": True, "verified_cleanup_preserved_attempt": True,
            "fallback_to_prior_checkpoint_verified": True, "lost_progress_no_b0_restart": True}


def check(root):
    plan = build()
    queue = dispatch.Queue(plan, root, COMMIT, 0.05, None)
    lock_root = root / "locks"
    lock_root.mkdir()
    for gpu in dispatch.DEVICES:
        (lock_root / f"{gpu}.lock").touch()
    with patch.object(dispatch, "LOCKS", lock_root):
        assert queue.take_lease(dispatch.GPU1)
        first = queue.select_grid(time.monotonic())
        with patch.object(queue, "worker_argv",
                          side_effect=lambda job, path: [sys.executable, "-c", WORKER, str(path)]):
            queue.launch(first, dispatch.GPU1, time.monotonic())
            worker = queue.children[first["id"]]
            assert worker.process.wait(timeout=10) == 0
            queue.reap(time.monotonic())
            entry = queue.state["jobs"][first["id"]]
            assert not queue.children and entry["state"] == "COMPLETE"
            assert entry["attempts"][0]["exit_code"] == 0
            assert Path(entry["attempts"][0]["path"], "job.json").is_file()
            assert queue.select_grid(time.monotonic())["id"] == "grid-instruments-ed-42-pu"
        queue.devices[dispatch.GPU1].lease.close()
    try:
        dispatch.Queue(plan, root, COMMIT, 0.05, None)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Queue recreated with an already claimed durable output")
    return {"fixture_cases": ["actual marked CPU child", "atomic spec and claim", "terminal receipt",
                              "automatic next job", "existing queue refused", "both GPU slot caps",
                              "global first train start order", "phase gate slot retention",
                              "GRID drain and two-slot refill", "next LLaMA after terminal"],
            "simulated_admission_sequence": check_admission(root / "admission"),
            "migration_fixture": check_inheritance(root / "inheritance"),
            "recovery_fixture": check_recovery(root / "recovery"), "formal_updates": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detached", action="store_true")
    args = parser.parse_args()
    if args.detached:
        result = Path(os.environ["GRID_JOB_DIR"]) / "output"
        root = result / "fixture"
        root.mkdir()
        dispatch.atomic(result / "fixture-start.json", {"at": dispatch.utc(), "pid": os.getpid()})
        time.sleep(22)
        dispatch.atomic(result / "fixture-result.json", check(root))
    else:
        with TemporaryDirectory() as path:
            print(json.dumps(check(Path(path)), indent=2))


if __name__ == "__main__":
    main()
