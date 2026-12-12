"""Estimate remaining LLaMA evaluation from live QU progress and completed PU timings."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
from zoneinfo import ZoneInfo

CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")
NY = ZoneInfo("America/New_York")
QU = "llama-letter-instruments-a0-42-qu"
PU = "llama-letter-instruments-a0-42-pu"


def load(path):
    return json.loads(path.read_bytes())


def stamp(time):
    return {"utc": time.isoformat(), "new_york": time.astimezone(NY).isoformat()}


def evidence(snapshot, job):
    return snapshot["worker_evidence"][job]


def evaluation(pipeline):
    return {stage["request"]["condition"]: stage for key, stage in pipeline["stages"].items()
            if key.startswith("evaluation-")}


def validation(pipeline):
    return {stage["request"]["step"]: {"users": stage["metrics"]["Normal"]["users"],
                                       "hit@5": stage["metrics"]["Normal"]["hit@5"]}
            for key, stage in pipeline["stages"].items() if key.startswith("validation-")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("observations", type=Path, nargs="+")
    args = parser.parse_args()
    observations = sorted((load(p) for p in args.observations), key=lambda obs: obs["started_capture_at"])
    latest = observations[-1]
    now = datetime.fromisoformat(latest["started_capture_at"])
    matrix = {job["id"]: job for job in load(args.matrix)["jobs"]}
    q = latest["queue"]
    meta = evidence(latest, QU)["metadata"]
    qu = meta["pipeline.json"]
    state = meta["status.json"]
    coverage = {}
    settled = evaluation(qu)
    for condition in CONDITIONS:
        if condition in settled:
            coverage[condition] = {"state": "complete", "users": settled[condition]["metrics"][condition]["users"]}
        elif condition == state.get("condition"):
            coverage[condition] = {"state": "running", "users_from_tail_index":
                                   evidence(latest, QU)["prediction_progress"][condition]["users"]}
        else:
            coverage[condition] = {"state": "not_started", "users": 0}

    target = matrix[QU]["test_users"]
    active = state.get("condition")
    assert target == matrix[PU]["test_users"] and active == "Normal" and not settled
    committed = sorted(stage["checkpoint"]["step"] for key, stage in qu["stages"].items()
                       if key.startswith("train-"))
    valid = validation(qu)
    assert committed == sorted(valid) == list(range(64, 385, 64))
    assert {x["users"] for x in valid.values()} == {512}
    pu = evaluation(evidence(latest, PU)["metadata"]["pipeline.json"])
    pu_seconds = {condition: pu[condition]["metrics"][condition]["seconds"] for condition in CONDITIONS}
    b0_seconds = {condition: latest["e_original"]["conditions"][condition]["completed_metric"]["seconds"]
                  for condition in CONDITIONS}
    samples = []
    for observation in observations:
        ev = evidence(observation, QU)
        if ev["metadata"]["status.json"].get("token") == state["token"]:
            at = datetime.fromisoformat(observation["started_capture_at"])
            if active in ev["prediction_progress"]:
                samples.append((at, ev["prediction_progress"][active]["users"]))
    recent_users = samples[-1][1] - samples[0][1]
    sampled_seconds = (samples[-1][0] - samples[0][0]).total_seconds()
    stage_loaded_at = evidence(latest, QU)["metadata"]["status.json"]["started_unix"]
    active_state = latest["captured_worker_files"].get(QU, {}).get("active_stage_worker", {})
    began_unix = active_state.get("unix", stage_loaded_at)
    since_start = now.timestamp() - began_unix
    overall_pace = since_start / samples[-1][1]
    if recent_users > 0 and sampled_seconds >= 240:
        recent_pace = sampled_seconds / recent_users
    else:
        recent_pace = None
    # Keep the whole-condition mean as the central estimate for heterogeneous histories.
    remaining_users = target - samples[-1][1]
    remaining_active = overall_pace * remaining_users
    raw_remaining_pu = sum(seconds for cond, seconds in pu_seconds.items() if cond != active)
    observed_seconds = pu[active]["metrics"][active]["seconds"]
    # Adjust condition proxies using the QU/PU Normal elapsed-to-coverage ratio.
    ratio = (overall_pace * target) / observed_seconds
    other_center = raw_remaining_pu * ratio
    scenarios = {}
    for label, normal_factor, later_factor, handoff in (
        ("faster", .9, .9, 60), ("center", 1.0, 1.0, 120), ("slower", 1.2, 1.2, 240)
    ):
        t = now + timedelta(seconds=remaining_active * normal_factor)
        finishes = {active: stamp(t)}
        for condition in CONDITIONS[1:]:
            t += timedelta(seconds=pu_seconds[condition] * ratio * later_factor + handoff)
            finishes[condition] = stamp(t)
        t += timedelta(seconds=20)  # Coordinator observes the completed worker on its next tick.
        scenarios[label] = {"condition_ends": finishes, "campaign_settles_near": stamp(t),
                            "remaining_wall_seconds": (t - now).total_seconds()}
    print(json.dumps({
        "cutoff": stamp(now), "job": QU, "attempt": q["jobs"][QU]["attempts"][-1]["path"],
        "coordinator_job_id": q["job_id"], "committed_training_steps": committed,
        "last_update": max(committed), "training_updates_expected": matrix[QU]["optimizer_updates"],
        "committed_training_windows": qu["stages"][f"train-{max(committed):06d}"]["windows_consumed"],
        "validation": valid, "selected": meta["selected.json"]["best"],
        "coverage_by_condition": coverage, "expected_users_per_condition": target,
        "expected_user_condition_pairs": target * len(CONDITIONS),
        "latest_active_users": samples[-1][1], "active_prediction_samples": [
            {"timestamp": stamp(at), "users_from_tail_index": users} for at, users in samples],
        "active_phase_elapsed_seconds": since_start,
        "normal_overall_seconds_per_user": overall_pace,
        "measured_recent_seconds_per_user": recent_pace,
        "measured_recent_seconds": sampled_seconds, "measured_recent_users_added": recent_users,
        "historical_same_campaign_pu_seconds_by_condition": pu_seconds,
        "historical_experiment_e_b0_seconds_by_condition": b0_seconds,
        "predicted_normal_seconds_remaining": remaining_active,
        "predicted_four_later_conditions_seconds_excluding_gates": other_center,
        "scale_from_qu_normal_coverage_relative_to_pu": ratio,
        "scenarios": scenarios, "all_74_success_eta": None,
        "expected_campaign_outcome_under_current_state": "BLOCKED",
        "expected_coordinator_exit_code_under_current_state": 2,
        "reason": "GRID Instruments causal DO QF is terminal FAILED. No additional GRID cells are dispatchable.",
        "assumptions": "Scenario bounds vary rates and phase-gate overhead, assume continuous currently "
                       "authorized work without new failures or long resource interruptions. A tail index "
                       "estimates live row coverage pending final native verification.",
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
