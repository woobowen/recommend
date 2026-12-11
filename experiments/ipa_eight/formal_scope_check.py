"""CPU-only regression checks for scoped admission, recovery and completion."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import Mock, patch

from . import formal_dispatch as dispatch
from . import formal_scope_handoff as handoff
from .formal_matrix import build
from .formal_scope import extend, install, read_scope

OLD = "a" * 40
NEW = "b" * 40
PREVIOUS = "ipa-formal-legacy-fixture"
SCOPED = "ipa-formal-scoped-fixture"
NEXT = "ipa-formal-scoped-next-fixture"
GPU0, GPU1 = dispatch.DEVICES


def verified_runner(root, name, commit):
    runner = root / name
    runner.mkdir()
    dispatch.atomic(runner / "request.json", {"job_id": name, "capture_version": commit})
    dispatch.atomic(runner / "status.json", {
        "worker_may_be_live": False,
        "cleanup": {"verified": True, "last_observation": {"verified_empty": True}},
    })
    return runner


def recover(plan, root, runner, name):
    with patch.dict(os.environ, {"GRID_JOB_ID": name}):
        return dispatch.Queue(plan, root, NEW, 0, None, recover=runner)


def check(root):
    plan = build()
    by_method = {job["method"]: job for job in plan["jobs"] if job["family"] == "llama"}
    pu, qu, beam = (by_method[method]["id"] for method in ("PU", "QU", "Beam-QU"))
    with patch.dict(os.environ, {"GRID_JOB_ID": PREVIOUS}):
        old = dispatch.Queue(plan, root, OLD, 0, None)
    old.state["grid_preflight"]["status"] = "PASSED"
    old.persist()
    (root / ".campaign.lock").touch()
    (root / "jobs").mkdir()
    (root / "cutover").mkdir()
    scope = install(root, PREVIOUS, OLD, ["PU", "QU"])
    assert len(scope["initial_legacy_launch_guards"]) == 6
    for name in scope["initial_legacy_launch_guards"]:
        with patch.object(dispatch.subprocess, "Popen") as spawn:
            old.devices[GPU0].lease = Mock()
            old.launch(old.jobs[name], GPU0, 120)
            spawn.assert_not_called()
        assert old.state["jobs"][name]["reason"] == "spawn_failed"
        assert not (root / "jobs" / name / "attempt-001").exists()

    stale = by_method["PF"]["id"]
    old.state["jobs"][stale].update(state="CLAIMED", reason="old_unstarted_claim")
    old.persist()
    predecessor = verified_runner(root, PREVIOUS, OLD)
    queue = recover(plan, root, predecessor, SCOPED)
    assert len(queue.jobs) == 80 and queue.select_grid(120)["family"] == "grid"
    statuses = queue.state["jobs"]
    assert sum(item["dispatch_eligibility"] == "ALLOWED" for item in statuses.values()) == 74
    assert statuses[beam]["state"] == "PENDING"
    assert statuses[beam]["attempts"][0]["scope_observation"] == "legacy_launch_denied_before_worker_spawn"
    assert statuses[stale]["state"] == "RETRY" and statuses[stale]["dispatch_eligibility"] == "DEFERRED"
    assert queue.select_llama(GPU0, 120)["id"] == pu
    queue.host_available_bytes = 120 * dispatch.GIB
    for gpu in (GPU0, GPU1):
        queue.devices[gpu].observed = {"free": 24084}
        queue.devices[gpu].quiet_since = 0
    with patch.object(dispatch.subprocess, "Popen") as spawn:
        queue.launch(queue.jobs[beam], GPU0, 120)
        spawn.assert_not_called()
    assert len(statuses[beam]["attempts"]) == 1
    for live, done, occupied, idle in ((qu, pu, GPU1, GPU0), (pu, qu, GPU0, GPU1)):
        statuses[live].update(state="ACTIVE", first_stage_started_unix=1)
        statuses[done].update(state="COMPLETE", first_stage_started_unix=1)
        statuses[beam].update(state="RETRY", retry_gpu=idle, first_stage_started_unix=1)
        queue.children[live] = dispatch.Child(queue.jobs[live], occupied, root / live,
                                               Mock(), {}, "fixture", 120)
        assert queue.select_llama(idle, 120) is None and not queue.await_llama_retry(idle)
        with patch.object(queue, "launch") as launch, patch.object(queue, "pause_one") as pause:
            queue.admit(idle, 120, under_lease=True)
            assert launch.call_args.args[0]["family"] == "grid"
            pause.assert_not_called()
        queue.children.clear()
    statuses[qu].update(state="RETRY", retry_gpu=GPU1)
    assert queue.select_llama(GPU1, 120)["id"] == qu and queue.await_llama_retry(GPU1)
    assert queue.select_llama(GPU0, 120) is None
    statuses[qu]["state"] = "COMPLETE"
    statuses[pu]["state"] = "COMPLETE"
    assert queue.terminal() is None and queue.select_grid(120) is not None
    for job in queue.jobs.values():
        if job["family"] == "grid":
            statuses[job["id"]]["state"] = "COMPLETE"
    statuses[qu]["state"] = "ACTIVE"
    assert queue.terminal() is None
    statuses[qu]["state"] = "FAILED"
    assert queue.terminal() == "BLOCKED"
    statuses[qu]["state"] = "COMPLETE"
    queue.persist()

    scoped_runner = verified_runner(root, SCOPED, NEW)
    reopened = recover(plan, root, scoped_runner, NEXT)
    assert reopened.scope == scope and reopened.terminal() == "COMPLETE_WITH_DEFERRED"
    with patch.object(reopened, "tick"):
        assert reopened.run() == 0
    next_runner = verified_runner(root, NEXT, NEW)
    try:
        recover(plan, root, next_runner, "ipa-formal-fixture-denied")
    except ValueError:
        pass
    else:
        raise AssertionError("Same revision reopened a completed scope")
    with (root / ".campaign.lock").open("r+b") as busy:
        fcntl.flock(busy, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            extend(root, 1, ["Beam-QU"], "Isolated explicit approval")
        except BlockingIOError:
            pass
        else:
            raise AssertionError("Changed policy while a coordinator held the campaign lock")
    revision = extend(root, 1, ["Beam-QU"], "Isolated explicit approval")
    assert read_scope(root, plan) == revision and revision["revision"] == 2
    assert (root / "jobs" / beam).stat().st_mode & 0o777 == 0o700
    reopened.state["jobs"][beam].update(state="PENDING")
    reopened.state["jobs"][beam].pop("first_stage_started_unix")
    reopened.state["jobs"][beam].pop("retry_gpu")
    reopened.persist()
    authorized = recover(plan, root, next_runner, "ipa-formal-fixture-authorized")
    assert authorized.select_llama(GPU0, 120)["id"] == beam
    assert authorized.state["jobs"][stale]["dispatch_eligibility"] == "DEFERRED"
    assert authorized.terminal() is None
    (root / "execution-scope.json").rename(root / "missing-fixture-policy.json")
    try:
        read_scope(root, plan)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing policy allowed legacy fallback")
    return {
        "research_cells": 80, "initial_eligible": 74, "initial_deferred": 6, "formal_updates": 0,
        "pu_first_qu_first": "grid_backfill_with_no_deferred_reservation",
        "authorized_retry": "QU_only", "legacy_retry_and_claim": "preserved_and_ineligible",
        "deferred_launch_before_popen": "denied",
        "both_llama_complete": "remaining_grid_selectable", "grid_complete_qu_active": "continue",
        "allowed_failure": "BLOCKED", "all_allowed_complete": "COMPLETE_WITH_DEFERRED_exit_0",
        "recovery": "same_policy_and_no_same_revision_reopen",
        "explicit_fixture_approval": "one_method_only_under_campaign_lock",
        "missing_policy": "fail_closed",
    }


def check_drained_handoff(root):
    root.mkdir()
    plan = build()
    with patch.dict(os.environ, {"GRID_JOB_ID": PREVIOUS}):
        old = dispatch.Queue(plan, root, OLD, 0, None)
    old.state["grid_preflight"]["status"] = "PASSED"
    (root / "cutover").mkdir()
    (root / "jobs").mkdir()
    scope = install(root, PREVIOUS, OLD, ["PU", "QU"])
    workers = {}
    for index, job in enumerate([plan["jobs"][0], *plan["jobs"][72:74]], start=101):
        name = job["id"]
        path = root / "jobs" / name / "attempt-001"
        path.mkdir(parents=True)
        token = f"attempt-{index}"
        proc = {"pid": index, "start_ticks": index}
        old.state["jobs"][name].update(state="ACTIVE", attempts=[
            {"path": str(path), "process": proc, "token": token, "gpu": GPU0 if index != 103 else GPU1}
        ])
        if job["family"] == "grid":
            checkpoint = path / "last.pt"
            checkpoint.write_bytes(b"isolated GRID fixture")
            dispatch.atomic(path / "result.json", {"id": name, "status": "PAUSED",
                                                   "checkpoint": str(checkpoint), "step": 117})
            continue
        gate = {"job_id": name, "config_sha256": "fixture-config", "token": f"gate-{index}",
                "phase": "validation", "condition": None, "step": 64}
        dispatch.atomic(path / "status.json", {**gate, "status": "WAITING_PHASE"})
        dispatch.atomic(path / "phase_request.json", gate)
        dispatch.atomic(path / "pipeline.json", {"job_id": name, "config_sha256": "fixture-config",
                                                  "stages": {"train-000064": {}}})
        workers[token] = [proc]
    old.persist()
    with (patch.object(handoff, "zombie_exit", side_effect=lambda process, _: 0 if process["pid"] == 101 else None),
          patch("experiments.ipa_eight.formal_handoff.marked_members", side_effect=workers.get)):
        drained = handoff.drain(root, old.jobs, old.state, {"worker": {"pid": 10}}, root / "events.jsonl",
                                root / "cutover" / "pause.json")
    assert {record["reason"] for record in drained.values()} == {
        "scope_handoff_at_committed_llama_stage", "scope_handoff_grid_checkpoint"}
    receipt = {"execution_scope": scope, "previous_job_id": PREVIOUS, "previous_commit": OLD,
               "queue_sha256": hashlib.sha256((root / "queue.json").read_bytes()).hexdigest(),
               "drained": drained, "at": dispatch.utc()}
    runner = verified_runner(root, PREVIOUS, OLD)
    with patch.dict(os.environ, {"GRID_JOB_ID": SCOPED}):
        new = dispatch.Queue(plan, root, NEW, 0, None, recover=runner, scope_handoff=receipt)
    for name, record in drained.items():
        status = new.state["jobs"][name]
        assert status["state"] == "RETRY" and status["source_commit"] == OLD
        assert status["resume_from"] == record["path"] and len(status["attempts"]) == 1
    assert new.state["commit"] == NEW
    return {"drained_grid": 1, "committed_llama_phase_gates": 2, "worker_source_commit_preserved": True}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result = check(root)
        result["handoff_fixture"] = check_drained_handoff(root / "handoff-fixture")
        print(json.dumps(result, indent=2))
