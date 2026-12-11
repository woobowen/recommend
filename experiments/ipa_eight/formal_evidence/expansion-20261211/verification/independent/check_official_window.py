"""Independent readback of the primary operator's dated 30-minute raw samples."""
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median
import json
import math
import sys

EXPECTED = "242bb992b8a23805e0b3f64518c3d6a80ecda026"
QU = "llama-letter-instruments-a0-42-qu"
PU = "llama-letter-instruments-a0-42-pu"
KEYS = ("total_loss", "actor", "forward_kl", "gold_ntp",
        "gradient_norm_preclip", "max_abs_ratio_delta", "wall_sec")


def read(path):
    return json.loads(path.read_bytes())


def compact(path):
    data = read(path)
    queue = data["queue"]
    assert queue["commit"] == EXPECTED and len(queue["jobs"]) == 80
    assert data["runner"]["status"] == "RUNNING" and data["queue"]["job_id"] == data["job_id"]
    assert data["e_original"]["runner"]["status"] == "SUCCEEDED"
    job = queue["jobs"][QU]
    wrapper = job["attempts"][-1]
    assert job["state"] == "ACTIVE" and job["attempt"] == 1 and wrapper["source_commit"] == EXPECTED
    assert wrapper["resume_from"] is None
    latest = data["worker_evidence"][QU]
    updates = [json.loads(line) for log in latest["logs"] if
               log["file"].endswith("/stages/train-000064/updates.jsonl")
               for line in log["raw_complete_lines"]]
    assert updates and [row["step"] for row in updates] == list(range(1, updates[-1]["step"] + 1))
    for row in updates:
        assert all(math.isfinite(row[k]) for k in KEYS)
        assert row["max_abs_ratio_delta"] <= .001 and row["gradient_norm_preclip"] > 0
        assert row["windows"] == 4 and row["trainable_tensors_with_grad"] == 450
        assert row["frozen_tensors_with_grad"] == []
    claims = Counter()
    for logical_id, slot in queue["jobs"].items():
        if slot["state"] == "ACTIVE":
            claims[slot["gpu"], logical_id.split("-")[0]] += 1
    for device in data["fresh_gpus"]:
        assert claims[device, "llama"] <= 1 and claims[device, "grid"] <= 2
    return {
        "at": data["started_capture_at"], "pid": updates[-1]["pid"], "step": updates[-1]["step"],
        "updates": updates, "attempt": wrapper["path"], "gpu": job["gpu"],
        "pu_phase": data["worker_evidence"][PU]["metadata"]["status.json"]["phase"],
        "fresh_gpu": data["fresh_gpus"], "runner_identity": data["runner"]["worker"],
        "git_ref": queue["commit"], "grid_statuses": dict(Counter(st["state"] for key, st in queue["jobs"].items()
                                                               if key.startswith("grid-"))),
    }


root = Path(sys.argv[1])
independent_captures = [read(Path(path)) for path in sys.argv[2:]]
official = [compact(root / f"T{minute:02}.json") for minute in (0, 15, 30)]
for sample in independent_captures:
    independent = sample["active"][QU]["first_train_stage"]["update_records"]["updates"]
    for published in official:
        count = min(len(independent), len(published["updates"]))
        assert independent[:count] == published["updates"][:count]
for start, end in zip(official[:-1], official[1:]):
    assert start["attempt"] == end["attempt"] and start["pid"] == end["pid"]
    assert start["gpu"] == end["gpu"] and start["runner_identity"] == end["runner_identity"]
    assert start["step"] < end["step"] and start["updates"] == end["updates"][:start["step"]]
elapsed = (datetime.fromisoformat(official[-1]["at"]) - datetime.fromisoformat(official[0]["at"])).total_seconds()
middle_elapsed = (datetime.fromisoformat(official[1]["at"]) - datetime.fromisoformat(official[0]["at"])).total_seconds()
assert elapsed >= 1800 and 600 <= middle_elapsed <= 1200
all_updates = official[-1]["updates"]
for sample in official:
    del sample["updates"]
print(json.dumps({
    "scope": "independent read of primary T00/T15/T30 and cross-check against own raw reads",
    "observations": official, "server_observation_duration_seconds": elapsed,
    "middle_offset_seconds": middle_elapsed, "modeled_validation_or_evaluation_for_qu": False,
    "real_qu_optimizer_updates": len(all_updates), "measured_median_s_per_step": median(x["wall_sec"] for x in all_updates),
    "max_abs_ratio_delta": max(x["max_abs_ratio_delta"] for x in all_updates),
    "finite_losses_gradients_and_no_grad_on_frozen_tensors": True,
    "physical_slot_limit_verified_at_snapshots": True,
    "independent_raw_capture_count": len(independent_captures),
}, ensure_ascii=False, indent=2))
