"""Recompute the completed R1 mixed QU scene from read-only new-server artifacts."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import median

JOB = "ipa-eight-bench-20261209-r1"
SCENE = "mixed-llama-qu"
RUN = Path("/data/bwwu/ipa-eight-20261209/benchmarks") / JOB
RUNNER = Path("/home/bwwu/grid-audits/sid-extensions-p0/jobs") / JOB
scene_root = RUN / SCENE
hashes = {}


def read_text(path):
    raw = path.read_bytes()
    hashes[str(path)] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    return raw.decode()


def doc(path):
    return json.loads(read_text(path))


def closed_rows(path):
    return [json.loads(line) for line in read_text(path).splitlines()]


def live_rows(path):
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            yield json.loads(line)


def window(r):
    return r["start_monotonic_ns"], r["end_monotonic_ns"]


def bound(rows, begin, end):
    return [r for r in rows if r["phase"] == "measure"
            and begin <= r["start_monotonic_ns"] < r["end_monotonic_ns"] <= end]


def progress(rows, begin, end):
    measured = [r for r in rows if r["phase"] == "measure"]
    return {
        "started": [r["step"] for r in measured if begin <= r["start_monotonic_ns"] < end],
        "completed": [r["step"] for r in measured if begin < r["end_monotonic_ns"] <= end],
        "step_intervals_overlapping": [{"step": r["step"], "interval_ns": window(r)}
                                       for r in measured if max(begin, r["start_monotonic_ns"])
                                       < min(end, r["end_monotonic_ns"])],
    }


r = doc(RUNNER / "request.json")
commit = r["capture_version"]
gpu = r["env"]["CUDA_VISIBLE_DEVICES"]
assert JOB == r["job_id"] and SCENE in r["argv"]
plan = doc(scene_root / "scenario.json")
assert plan["id"] == SCENE and plan["lifecycle"] == "mixed"
scene_result = doc(scene_root / "result.json")
assert scene_result["outcome"] == "completed" and not scene_result["failed_stages"]
events = []
for row in live_rows(RUN / "coordinator.jsonl"):
    if row.get("scenario") == SCENE:
        events.append(row)
        if row["event"] == "scenario_result":
            break
assert events[-1] == scene_result
assert not any(e["event"] == "cleanup_signal" for e in events)
assert events[-2]["event"] == "session_clear"
# Hash only the stable scenario slice from the live data stream.
events_canonical = json.dumps(events, sort_keys=True, separators=(",", ":")).encode()
events_sha = hashlib.sha256(events_canonical).hexdigest()
retcodes = [(e["worker"], e["stage"], e["pid"], e["returncode"], e["marker_present"])
            for e in events if e["event"] == "exit"]
assert len(retcodes) == 5 and all(row[3] == 0 and row[4] for row in retcodes)
training_window = next(e for e in events if e["event"] == "measurement_end" and e["kind"] == "mixed_training")
begin, end = window(training_window)
start = next(e for e in events if e["event"] == "measurement_start")
assert begin == start["start_monotonic_ns"] == max(start["first_steps"].values())
llama_spec = next(w for w in plan["workers"] if w["unit"].startswith("llama"))
llama_id = llama_spec["id"]
pid_by_worker = {}
per_worker = {}
peer_rows = {}
llama_dir = scene_root / llama_id
llama_rows = None

for spec in plan["workers"]:
    wid = spec["id"]
    folder = scene_root / wid
    p = doc(folder / "train-process.json")
    effective = doc(folder / "effective.json")
    identity = doc(folder / "identity.json")
    profile = doc(folder / "profile.json")
    launched = next(e for e in events if e["event"] == "launch"
                    and e["worker"] == wid and e["stage"] == "train")
    assert p["pid"] == launched["pid"] == identity["pid"]
    assert p["start_ticks"] == launched["identity"]["start_ticks"] == identity["start_ticks"]
    assert p["source_commit"] == effective["source_commit"] == commit
    assert p["cuda_index"] == 0 and p["cuda_visible_devices"] == gpu
    assert effective["unit"] == spec["unit"] and effective["method"] == spec["method"]
    assert profile == spec["profile"]
    steps = closed_rows(folder / "updates.jsonl")
    finite = ("actor", "forward_kl", "gold_ntp", "total_loss", "gradient_norm_preclip", "lr")
    assert all(all(math.isfinite(x[item]) for item in finite) for x in steps)
    assert [x["step"] for x in steps] == list(range(1, len(steps) + 1))
    assert all(x["training_row_indices"] == identity["inputs"]["indices"][x["step"]-1] for x in steps)
    assert all(x["lr"] == effective["lr"] * min(1.0, x["step"] / effective["warmup"]) for x in steps)
    assert all(x["windows"] == effective["batch"] for x in steps)
    measured = bound(steps, begin, end)
    assert len(measured) == training_window["completed_updates"][wid] and measured
    complete = doc(folder / "training_complete.json")
    actual_train = [x for x in steps if x["phase"] != "resume"]
    assert complete["updates"] == actual_train[-1]["step"]
    assert doc(folder / f"checkpoint-{complete['updates']}.json") == complete["checkpoint"]
    check = doc(folder / "parameters-train.json")
    assert check["changed"] and check["frozen_tensor_version_counters_unchanged"]
    pid_by_worker[wid] = p["pid"]
    per_worker[wid] = {
        "pid": p["pid"], "asset_checkpoint": identity["assets"].get("checkpoint"),
        "unit": spec["unit"], "method": spec["method"], "common_update_steps": [x["step"] for x in measured],
        "total_actual_train_updates": len(actual_train), "common_windows": sum(x["windows"] for x in measured),
        "mean_throughput_windows_per_second": sum(x["windows"] for x in measured) / ((end-begin)/1e9),
        "common_median_step_seconds": median(x["wall_sec"] for x in measured),
        "train_peak_allocated_bytes": max(x["cuda_peak_allocated_B"] for x in actual_train),
        "train_peak_reserved_bytes": max(x["cuda_peak_reserved_B"] for x in actual_train),
        "checkpoint": complete["checkpoint"],
        "frozen_counters_unchanged": check["frozen_tensor_version_counters_unchanged"],
    }
    if wid == llama_id:
        llama_rows = measured
    else:
        peer_rows[wid] = steps

assert len(llama_rows) == 3 and [x["step"] for x in llama_rows] == [3, 4, 5]
peer_by_llama_step = []
for step in llama_rows:
    u, v = window(step)
    counts = {peer: len(progress(rows, u, v)["completed"]) for peer, rows in peer_rows.items()}
    assert all(counts.values())
    peer_by_llama_step.append({"llama_step": step["step"], "interval_ns": [u, v],
                               "seconds": step["wall_sec"], "peer_update_completions": counts})

resumed = doc(llama_dir / "resumed.json")
resume_complete = doc(llama_dir / "resume_complete.json")
validation = scene_root / "direct-evaluation"
native = doc(validation / "native_validation_window.json")
axis = doc(validation / "validation_axis.json")
native_settings = doc(validation / "evaluation/effective_eval.json")
metrics = doc(validation / "evaluation.json")
pred = closed_rows(validation / "evaluation/Normal/predictions.jsonl")
eval_checkpoint = doc(validation / "evaluated_checkpoint.json")
eval_origin = doc(validation / "evaluated_checkpoint_origin.json")
resume_pid = doc(llama_dir / "resume-process.json")["pid"]
eval_pid = doc(validation / "evaluate-process.json")["pid"]
assert len({pid_by_worker[llama_id], resume_pid, eval_pid}) == 3
assert resumed["checkpoint"] == per_worker[llama_id]["checkpoint"] and resumed["checkpoint"]["step"] == 5
assert resumed["cursor"]["job_id"] == JOB and resumed["cursor"]["source_commit"] == commit
assert resumed["cursor"]["windows_consumed"] == 20 and resumed["exact_parameter_optimizer_rng_readback"]
assert resumed["cursor"]["schedule_sha256"] == doc(llama_dir / "identity.json")["inputs"]["row_identities_sha256"]
assert resume_complete["updates"] == 6 and eval_checkpoint == resume_complete["checkpoint"]
assert eval_checkpoint == doc(llama_dir / "checkpoint-6.json")
assert eval_origin["job_id"] == JOB and eval_origin["source_commit"] == commit
resume_steps = [x for x in closed_rows(llama_dir / "updates.jsonl") if x["phase"] == "resume"]
assert len(resume_steps) == 1 and resume_steps[0]["step"] == 6
assert resume_steps[0]["pid"] == resume_pid and resume_steps[0]["training_row_indices"] == resumed["next_indices"]
assert native_settings["dtype"] == "bfloat16" and not native_settings["quantized"]
assert native_settings["num_beams"] == 20 and native_settings["max_history_items"] == 20
assert len(pred) == metrics["Normal"]["users"] == len(axis["history_lengths"]) == 4
assert max(axis["history_lengths"]) >= 17
assert all(len(x["candidates"]) == 20 for x in pred) and metrics["Normal"]["candidates"] == 80
assert native["pid"] == eval_pid
n0, n1 = window(native)
evaluation = next(e for e in events if e["event"] == "mixed_evaluation" and e["label"] == "direct")
assert window(evaluation)[0] < native["model_loaded_monotonic_ns"] < n0 < n1 < window(evaluation)[1]
training_exit = next(e for e in events if e["event"] == "exit" and e["pid"] == pid_by_worker[llama_id])
resume_exit = next(e for e in events if e["event"] == "exit" and e["pid"] == resume_pid)
assert training_exit["monotonic_ns"] < resume_steps[0]["start_monotonic_ns"] and resume_exit["monotonic_ns"] < window(evaluation)[0]
native_progress = {peer: progress(rows, n0, n1) for peer, rows in peer_rows.items()}
full_counts = {peer: len(progress(rows, *window(evaluation))["completed"]) for peer, rows in peer_rows.items()}
assert evaluation["peer_updates"] == full_counts and all(full_counts.values())
assert evaluation["native_peer_updates"] == {peer: len(x["completed"]) for peer, x in native_progress.items()}
assert all(x["step_intervals_overlapping"] for x in native_progress.values())

train_pids = set(pid_by_worker.values())
eval_pids = (train_pids - {pid_by_worker[llama_id]}) | {eval_pid}
train_samples = joint_training_samples = native_samples = joint_native_samples = 0
peaks = {"train": 0, "native_validation": 0, "full_evaluation": 0}
seen_pids_wrong_gpu = set()
relevant_pid_set = train_pids | {eval_pid, resume_pid}
for sample in live_rows(RUN / "resources.jsonl"):
    ts = sample["monotonic_ns"]
    if ts > scene_result["monotonic_ns"]:
        break
    if sample.get("scenario") != SCENE:
        continue
    target_board = next(d for d in sample["devices"] if d["uuid"] == gpu)
    pids = {int(app["pid"]) for app in sample["apps"] if app["gpu_uuid"] == gpu}
    outside = {int(app["pid"]) for app in sample["apps"] if app["gpu_uuid"] != gpu}
    seen_pids_wrong_gpu |= relevant_pid_set & outside
    board_used = int(target_board["memory.used"])
    if begin <= ts <= end:
        peaks["train"] = max(peaks["train"], board_used)
        train_samples += 1
        joint_training_samples += train_pids <= pids
    if window(evaluation)[0] <= ts <= window(evaluation)[1]:
        peaks["full_evaluation"] = max(peaks["full_evaluation"], board_used)
    if n0 <= ts <= n1:
        peaks["native_validation"] = max(peaks["native_validation"], board_used)
        native_samples += 1
        joint_native_samples += eval_pids <= pids
assert not seen_pids_wrong_gpu and joint_training_samples and joint_native_samples

out = {
    "observed_at": datetime.now(timezone.utc).isoformat(), "commit": commit, "job": JOB,
    "scene": SCENE, "gpu_uuid": gpu, "result": scene_result, "worker_exit_records": retcodes,
    "event_slice_rows": len(events), "event_slice_canonical_sha256": events_sha,
    "common_training_window_ns": [begin, end], "common_training_seconds": (end-begin)/1e9,
    "training_target_samples": train_samples, "training_all_three_target_pid_samples": joint_training_samples,
    "native_target_samples": native_samples, "native_all_three_target_pid_samples": joint_native_samples,
    "resource_peak_board_used_mib": peaks, "worker_training": per_worker,
    "independent_coverage_each_full_llama_step": peer_by_llama_step,
    "checkpoints": {"resumed": resumed, "resume_complete": resume_complete, "evaluated": eval_checkpoint,
                    "evaluation_origin": eval_origin},
    "native": {"generation": native, "axis": axis, "beam": native_settings["num_beams"],
               "dtype": native_settings["dtype"], "candidates": metrics["Normal"]["candidates"],
               "full_evaluator_peer_completions": full_counts, "native_generation_peer_progress": native_progress},
    "small_file_identity": hashes,
}
print(json.dumps(out, indent=2))
