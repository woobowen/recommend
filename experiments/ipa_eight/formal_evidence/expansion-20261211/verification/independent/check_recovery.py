"""Check durable recovery from a terminated expanded queue; CPU/no GPUs."""
import json
import os
from pathlib import Path
import tempfile
import uuid
from unittest.mock import patch

from experiments.ipa_eight import formal_dispatch as d
from experiments.ipa_eight.formal_matrix import build

commit = "4" * 40
bundle = build()
old_id = "ipa-formal-independent-recovery-old"
new_id = "ipa-formal-independent-recovery-new"
grid, claimed = [item["id"] for item in bundle["jobs"][:2]]
pu, qu = [item["id"] for item in bundle["jobs"] if item["family"] == "llama"][:2]


def put(queue, name, state, n, *, resume_from=None, gpu=d.GPU0):
    path = queue.output / "jobs" / name / f"attempt-{n:03}"
    entry = queue.state["jobs"][name]
    entry["state"] = state
    entry["attempts"].append({"path": str(path), "token": uuid.uuid4().hex, "gpu": gpu,
                              "resume_from": str(resume_from) if resume_from else None})
    return path


with tempfile.TemporaryDirectory(prefix="ipa-independent-recover-") as temporary:
    root = Path(temporary)
    output = root / "output"
    output.mkdir()
    previous = root / old_id
    previous.mkdir()
    d.atomic(previous / "request.json", {"job_id": old_id, "capture_version": commit})
    recovered_runner = {
        "job_id": old_id, "status": "INTERRUPTED",
        "cleanup": {"verified": True, "last_observation": {"verified_empty": True}},
        "worker_may_be_live": False,
    }
    d.atomic(previous / "status.json", {**recovered_runner, "worker_may_be_live": True})
    with patch.dict(os.environ, {"GRID_JOB_ID": old_id}):
        before = d.Queue(bundle, output, commit, .01, None)
    before.state["grid_preflight"] = {"status": "PASSED"}
    grid_last = put(before, grid, "ACTIVE", 1)
    grid_last.mkdir(parents=True)
    (grid_last / "last.pt").write_text("fixture GRID checkpoint")
    claim_parent = put(before, claimed, "RETRY", 1)
    claim_parent.mkdir(parents=True)
    (claim_parent / "last.pt").write_text("fixture original GRID checkpoint")
    put(before, claimed, "CLAIMED", 2, resume_from=claim_parent)
    pu_pipeline = put(before, pu, "ACTIVE", 1)
    pu_pipeline.mkdir(parents=True)
    d.atomic(pu_pipeline / "pipeline.json", {"job_id": pu, "stages": {"train-000064": {}}})
    before.state["jobs"][pu]["first_stage_started_unix"] = 10
    qu_complete = put(before, qu, "ACTIVE", 1, gpu=d.GPU1)
    qu_complete.mkdir(parents=True)
    d.atomic(qu_complete / "result.json", {"status": "COMPLETE"})
    before.persist()
    old_bytes = (output / "queue.json").read_bytes()

    with patch.dict(os.environ, {"GRID_JOB_ID": new_id}):
        try:
            d.Queue(bundle, output, commit, .01, None, recover=previous)
        except ValueError:
            pass
        else:
            raise AssertionError("queue recovery accepted previous non-empty workgroup")
        assert (output / "queue.json").read_bytes() == old_bytes
        d.atomic(previous / "status.json", recovered_runner)
        q = d.Queue(bundle, output, commit, .01, None, recover=previous)
    assert (output / "cutover" / f"recovery-from-{old_id}.json").read_bytes() == old_bytes
    rows = q.state["jobs"]
    assert rows[grid]["state"] == rows[claimed]["state"] == rows[pu]["state"] == "RETRY"
    assert rows[grid]["resume_from"] == str(grid_last)
    assert rows[claimed]["resume_from"] == str(claim_parent)
    assert rows[pu]["resume_from"] == str(pu_pipeline)
    assert rows[pu]["retry_gpu"] == d.GPU0
    assert rows[qu]["state"] == "BLOCKED"
    assert rows[qu]["reason"] == "artifact_exit_code_unavailable_after_coordinator_loss"
    assert len(rows[claimed]["attempts"]) == 2
    assert q.state["job_id"] == new_id
    print(json.dumps({"scope": "isolated CPU recovery; simulated process termination and artifacts",
        "unverified_cleanup_refused": True, "original_queue_bytes_preserved": True,
        "grid_checkpoint_and_pu_pipeline_resume": True,
        "claim_interruption_keeps_older_checkpoint_pointer": True,
        "completion_without_actual_process_status_is_blocked": True,
        "existing_attempts_preserved": True, "distinct_successor_job": True}, indent=2))
