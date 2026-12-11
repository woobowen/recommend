"""Validate raw independent captures of the production run after real updates."""
from datetime import datetime
from pathlib import Path
from statistics import median
import json
import math
import sys

qu_id = "llama-letter-instruments-a0-42-qu"
pu_id = "llama-letter-instruments-a0-42-pu"
label = "ipa-formal-eight-20261211-01"


def read(path):
    return json.loads(Path(path).read_bytes())


def compact(observation):
    assert observation["queue_job"] == label
    new_runner = observation["new_runner"]
    assert new_runner["status"] == "RUNNING"
    assert observation["old_runner_status"] == "INTERRUPTED"
    assert observation["old_runner_cleanup_verified"]
    run = observation["active"][qu_id]
    train = run["first_train_stage"]
    cfg = train["effective"]
    assert cfg["method"] == "QU" and cfg["job_id"] == qu_id
    assert cfg["source_commit"] == run["source_commit"] == run["configured"]["source_commit"]
    assert cfg["source_commit"] == sys.argv[1]
    assert (cfg["updates"], cfg["batch"], cfg["group"], cfg["candidate_chunk"]) == (384, 4, 20, 5)
    assert run["configured"]["resume_from"] is None and run["configured"]["attempt"] == 1
    metadata = train["identity"]
    assert metadata["gpu_uuid"] == run["gpu"]
    assert metadata["source_commit"] == run["source_commit"] and metadata["method"] == "QU"
    assert metadata["schedule_sha256"] == observation["original_pu_first_train_identity"]["schedule_sha256"]
    reference = metadata["assets"]["reference_initial_trainables_sha256"]
    assert reference == observation["original_pu_first_train_identity"]["reference_initial_trainables_sha256"]
    delta = train["parameter_delta"]
    assert delta["step"] == 1 and delta["unchanged_frozen_version_counters"]
    assert delta["compared_lora_tensors"] == 448
    assert 0 < len(delta["changed_lora_tensors"]) <= 448
    update_records = train["update_records"]["updates"]
    assert update_records
    schedule = metadata["schedule_indices"]
    q_gpu_csv = [row for row in observation["gpu_csv"] if run["gpu"] in row]
    assert len(q_gpu_csv) == 1
    for number, row in enumerate(update_records, 1):
        assert row["step"] == number
        assert row["training_row_indices"] == schedule[(number - 1) * 4:number * 4]
        assert (row["windows"], row["groups"], row["candidates_per_group"], row["candidate_chunk"]) == (4, 4, 20, 5)
        assert all(math.isfinite(row[key]) for key in (
            "actor", "forward_kl", "gold_ntp", "total_loss", "gradient_norm_preclip", "max_abs_ratio_delta"))
        expected_total = row["actor"] + cfg["beta"] * row["forward_kl"] + cfg["lambda_ntp"] * row["gold_ntp"]
        assert math.isclose(expected_total, row["total_loss"], abs_tol=1e-12)
        assert 0 <= row["max_abs_ratio_delta"] <= cfg["replay_ratio_tolerance"]
        assert row["gradient_norm_preclip"] > 0
        assert row["gradient_clipped"] == (row["gradient_norm_preclip"] > cfg["grad_clip"])
        assert row["trainable_tensors_with_grad"] == 450 and not row["frozen_tensors_with_grad"]
        assert row["pid"] == train["stage_launch"]["pid"]
        assert set(map(int, row["reward_counts_percent"])) <= {0, 25, 50, 75, 100}
        assert sum(row["reward_counts_percent"].values()) == 80 and 0 <= row["valid"] <= 80
        assert 0 <= row["duplicates"] <= 80 and 0 <= row["zero_coefficient_groups"] <= 4
    return {
        "capture_ended": observation["capture_ended"],
        "first_stage_pid": train["stage_launch"]["pid"], "gpu_uuid": run["gpu"],
        "step": update_records[-1]["step"], "windows": update_records[-1]["step"] * 4,
        "updates": update_records, "all_finite": True, "reference_matches_original_pu_b0": True,
        "first_update_changed_lora_tensors": len(delta["changed_lora_tensors"]),
        "max_ratio_delta": max(row["max_abs_ratio_delta"] for row in update_records),
        "median_s_per_step": median(row["wall_sec"] for row in update_records),
        "max_torch_reserved_mib": max(row["cuda_peak_reserved_B"] for row in update_records) / (1024 ** 2),
        "official_validation_reached": bool(train.get("first_validation_receipt")),
        "fresh_gpu": q_gpu_csv[0],
        "runner": new_runner["worker"],
        "pu_phase": observation["active"].get(pu_id, {}).get("status", {}),
        "grid": {key: value["progress"] for key, value in observation["active"].items() if key.startswith("grid-")},
    }


samples = [compact(read(path)) for path in sys.argv[2:]]
for start, end in zip(samples[:-1], samples[1:]):
    assert start["runner"] == end["runner"]
    assert start["first_stage_pid"] == end["first_stage_pid"]
    assert start["step"] <= end["step"]
    assert start["updates"] == end["updates"][:start["step"]]
elapsed = (datetime.fromisoformat(samples[-1]["capture_ended"])
           - datetime.fromisoformat(samples[0]["capture_ended"])).total_seconds()
for item in samples:
    del item["updates"]
print(json.dumps({"scope": "non-author verification of independent live QU raw readbacks",
                  "within_capture_seconds": elapsed, "captures": samples}, indent=2))
