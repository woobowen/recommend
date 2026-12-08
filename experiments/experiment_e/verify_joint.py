"""Verify a terminal bounded Experiment E job from exported raw records."""

import argparse
import json
import math
from pathlib import Path
import statistics

from joint_job import CONDITIONS, file_sha, read_json
from job_evidence import records


def need(result, message):
    if not result:
        raise ValueError(message)


def verify_route(base, mode):
    name = base.name
    folder = Path(__file__).parent
    config = read_json(folder / f"{name}.json")
    effective = {**config, **config[mode]}
    axis_path = folder / config["validation_axis_file"]
    axis = read_json(axis_path)["rows"]
    status = read_json(base / "status.json")
    need(status["exit_code"] == 0, f"{name}: nonzero route exit")
    updates = []
    for segment in sorted(base.glob("train*")):
        if not segment.is_dir():
            continue
        identity = read_json(segment / "identity.json")
        planned = identity["schedule"]
        batch = effective["batch"]
        for row in records(segment / "updates.jsonl"):
            step = row["step"]
            need(step == len(updates) + 1, f"{name}: optimizer updates skipped or repeated")
            need(row["training_row_indices"] == planned[(step - 1) * batch:step * batch],
                 f"{name}: step {step} wrong row order")
            need(row["groups"] == batch and row["candidates_per_group"] == effective["group"],
                 f"{name}: step {step} wrong batch/G")
            need(row["parameter_tensors_with_grad"] == len(identity["trainable"]),
                 f"{name}: step {step} disconnected parameter")
            need(row["learning_rate"] == effective["lr"] * min(1, step / effective["warmup"]),
                 f"{name}: step {step} LR mismatch")
            need(all(math.isfinite(row[k]) for k in ("total_loss", "gradient_norm_preclip", "actor", "gold", "kl")),
                 f"{name}: step {step} nonfinite loss/gradient")
            updates.append(row)
    count = effective["updates"]
    need(len(updates) == count, f"{name}: training budget not reached")
    selected = read_json(base / "selected.json")
    need(selected["axis_sha256"] == file_sha(axis_path) and selected["last"]["step"] == count,
         f"{name}: selected receipt does not identify the axis and last step")
    metric, validations = effective["select_metric"], []
    vals = base / "train" if name == "grid" else base
    for val in sorted(vals.glob("validation-*")):
        step = int(val.name.split("-")[-1])
        if name == "grid":
            raw = list(records(val / "Normal.jsonl"))
            compare = ("user_id", "history_items", "target_item", "target_sid")
            receipt = read_json(val / "metrics.json")["Normal"]
        else:
            raw = list(records(val / "Normal" / "predictions.jsonl"))
            compare = ("row_idx", "user_id", "target_item_id", "history_item_ids", "target", "input_token_ids")
            receipt = read_json(val / "summary.json")["Normal"]
            native = read_json(val / "effective_eval.json")
            need(native["dtype"] == "bfloat16" and native["quantized"] is False and native["num_beams"] == 20
                 and native["prompt_id"] == 0, "LLaMA: unexpected BF16 beam protocol")
            need(set(read_json(val / "summary.json")) == {"Normal"}, "LLaMA: selection has non-Normal conditions")
        need(len(raw) == len(axis) == receipt["users"] == 512, f"{name}: incomplete fixed axis")
        need(all(all(entry[k] == fixed[k] for k in compare) for entry, fixed in zip(raw, axis)),
             f"{name}: generated records differ from frozen sample axis")
        recomputed = math.fsum(row["metrics"][metric] for row in raw) / len(raw)
        need(receipt[metric] == recomputed, f"{name}: reported metric differs from generated records")
        validations.append({"step": step, "score": recomputed, "users": len(raw), "summary": receipt})
    points = list(range(effective["validate_every"], count, effective["validate_every"])) + [count]
    need([row["step"] for row in validations] == points, f"{name}: validation intervals differ")
    winner = max(validations, key=lambda row: row["score"])
    need((selected["best"]["step"], selected["best"]["score"]) == (winner["step"], winner["score"]),
         f"{name}: wrong best step or tie policy")
    evaluation = read_json(base / "evaluation" / "effective.json")
    results = read_json(base / "evaluation" / "summary.json")
    need(set(results) == set(CONDITIONS) and evaluation["conditions"] == list(CONDITIONS)
         and evaluation["split"] == "validation"
         and evaluation["checkpoint"] == selected["best"]["checkpoint"]
         and evaluation["step"] == winner["step"], f"{name}: wrong checkpoint/conditions for bounded evaluator")
    resume = []
    if name == "llama":
        for path in sorted(base.glob("train-*/resumed.json")):
            state = read_json(path)
            completed = state["completed"]
            need(state["next_row_indices"] == updates[completed]["training_row_indices"],
                 "LLaMA: first update did not use restored schedule")
            need(state["consumed"]["windows_consumed"] == completed * effective["batch"],
                 "LLaMA: restored cursor does not match budget")
            previous = read_json(base / f"selection-{completed:06d}.json")
            need(state["best"] == previous["best"] and state["source"] == previous["last"]["checkpoint"],
                 "LLaMA: restored checkpoint and best identity disagree")
            need(state["tensor_and_all_rng_exact_readback"], "LLaMA: missing exact optimizer/parameter/RNG proof")
            resume.append(state)
        need(len(resume) == len(points) - 1, "LLaMA: missing resume receipt")
    times = [row["wall_sec"] for row in updates]
    stages = [row for file in sorted(base.glob("*/stages.jsonl")) for row in records(file)]
    return {"updates": updates, "validation": validations, "selected": selected, "status": status,
            "resume": resume, "allocator_peak_B": {key: max(row[key] for row in stages)
                                                 for key in ("peak_allocated_B", "peak_reserved_B")},
            "processed_windows": count * effective["batch"],
            "update_seconds": {"min": min(times), "median": statistics.median(times), "max": max(times)},
            "counts": {key: sum(row[key] for row in updates)
                       for key in ("hit", "mixed", "zero", "invalid", "duplicates")}}


def verify_evidence(root):
    job = root / "output"
    joint = read_json(job / "joint.json")
    mode = joint["mode"]
    need(mode in {"joint-check", "dual-check"}, "Verification accepts only bounded jobs")
    need(read_json(job / "joint-completed.json") == {"grid": 0, "llama": 0}, "Joint terminal success absent")
    data = {name: verify_route(job / name, mode) for name in ("grid", "llama")}
    for name, route in data.items():
        need(route["status"]["device"] == joint["placement"][name], f"{name}: GPU mapping differs")
    intervals = [(row["end_unix"] - row["wall_sec"], row["end_unix"]) for row in data["grid"]["updates"]]
    shared = []
    for update in data["llama"]["updates"]:
        end = update["end_unix"]
        start = end - update["wall_sec"]
        peers = sum(1 for left, right in intervals if left >= start and right <= end)
        shared.append({"llama_step": update["step"], "grid_full_updates_within": peers})
    if mode == "joint-check":
        need(any(row["grid_full_updates_within"] >= 2 for row in shared),
             "No evidence of unsynchronized same-card training progression")
    for summary in data.values():
        del summary["updates"]
    samples = list(records(job / "gpu.jsonl"))
    measured = {}
    for uuid in set(joint["placement"].values()):
        devices = [item for row in samples for item in row["devices"] if item["uuid"] == uuid]
        usage = [app for row in samples for app in row["apps"] if app["gpu_uuid"] == uuid]
        measured[uuid] = {"used_peak_MiB": max(int(device["memory.used"]) for device in devices),
                          "free_min_MiB": min(int(device["memory.free"]) for device in devices),
                          "total_MiB": sorted({int(device["memory.total"]) for device in devices}),
                          "reserved_MiB": sorted({int(device["memory.reserved"]) for device in devices}),
                          "process_peak_MiB": {
                              pid: max(int(app["used_memory"]) for app in usage if app["pid"] == pid)
                              for pid in sorted({app["pid"] for app in usage})},
                          "sample_count": len(devices)}
    return {"job_id": joint["job_id"], "mode": mode, "routes": data,
            "placement": joint["placement"], "independent_update_overlap": shared, "gpu": measured}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_evidence(args.snapshot), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
