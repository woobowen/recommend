#!/usr/bin/env python3
"""Reconcile E-LLaMA frozen inputs, formal stages, full update logs and saved diagnostics."""
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
LLAMA = RAW / "output/llama"
DERIVED = ROOT / "derived"


def read(path):
    return json.loads(path.read_bytes())


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp(unix):
    dt = datetime.fromtimestamp(unix, timezone.utc)
    return {name: dt.astimezone(zone).isoformat() for name, zone in
            (("UTC", timezone.utc), ("EST", ZoneInfo("America/New_York")),
             ("Asia/Shanghai", ZoneInfo("Asia/Shanghai")))}


def table(name, rows):
    with (DERIVED / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    request = read(RAW / "request.json")
    runner = read(RAW / "status.json")
    route = read(LLAMA / "status.json")
    selected = read(LLAMA / "selected.json")
    artifacts = {a["path"]: a for a in runner["artifacts"]}
    assert request["job_id"] == runner["job_id"] == route["job_id"] == selected["job_id"]
    assert runner["status"] == "SUCCEEDED" and route["event"] == "route_completed"
    assert runner["exit_code"] == route["exit_code"] == 0 and not runner["worker_may_be_live"]
    assert runner["cleanup"]["verified"] and runner["cleanup"]["reason"] == "NORMAL_EXIT_CHECK"
    assert runner["cleanup"]["last_observation"]["verified_empty"]
    canonical_request = json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    assert hashlib.sha256(canonical_request).hexdigest() == read(RAW / "accepted.json")["request_sha256"]
    raw_verified = []
    for path in sorted(LLAMA.rglob("*")):
        if path.is_file():
            relative = path.relative_to(RAW).as_posix()
            receipt = artifacts[relative]
            assert sha(path) == receipt["sha256"] and path.stat().st_size == receipt["bytes"], relative
            raw_verified.append(relative)
    route_snapshot = read(DERIVED / "snapshot-readback.json")
    assert route_snapshot["execution_commit"] == request["capture_version"]
    assert route_snapshot["runner"]["sha256"] == read(RAW / "accepted.json")["runner_sha256"]
    for path in (RAW / "frozen-source/server-request-readback.json",):
        for item in read(path):
            assert sha(RAW / "frozen-source" / item["frozen_path"]) == item["sha256"]
    config = read(LLAMA / "train-000064/effective.json")
    formal = read(RAW / "frozen-source/llama.json")
    assert all(config[k] == v for k, v in formal["formal"].items())
    assert all(config[key] == formal[key] for key in ("seed", "candidate_seed", "shuffle_seed",
                                                     "batch", "group", "candidate_chunk", "optimizer",
                                                     "lr", "lambda_ntp", "beta", "epsilon", "grad_clip"))
    assert config["assets"] == read(RAW / "frozen-source/llama_assets.json")
    assert config["mode"] == "formal" and config["seed"] == config["candidate_seed"] == config["shuffle_seed"] == 42
    axis = read(RAW / "frozen-source/validation-llama.json")
    assert config["validation_axis"] == axis["rows"] and config["validation_axis_sha256"] == selected["axis_sha256"]
    identity = read(LLAMA / "train-000064/identity.json")
    schedule = identity["schedule"]
    schedule_hash = hashlib.sha256(json.dumps(schedule, separators=(",", ":")).encode()).hexdigest()
    assert len(schedule) == len(set(schedule)) == config["updates"] * config["batch"] == 1536
    assert all(0 <= row < identity["train_rows"] == 131837 for row in schedule)
    assets = identity["assets"]
    native = read(LLAMA / "evaluation/effective_eval.json")
    assert all(native["data_identity"][key] == value for key, value in assets.items() if key in native["data_identity"])
    assert assets["b0_step"] == config["assets"]["baseline_step"] == 8240
    assert assets["b0_adapter_files"]["adapter_model.bin"]["sha256"] == config["assets"]["adapter_model_sha256"]
    assert (native["split"], native["dtype"], native["quantized"], native["num_beams"],
            native["num_return_sequences"], native["prompt_id"], native["max_history_items"],
            native["filter_items"], native["shuffle_seed"], native["requested_limit"]) == (
                "test", "bfloat16", False, 20, 20, 0, 20, False, 42, None)
    conditions = ["Normal", "S2", "S3a", "S3b", "S4"]
    assert list(read(LLAMA / "evaluation/summary.json")) == conditions
    effective = read(LLAMA / "evaluation/effective.json")
    assert effective["conditions"] == conditions and effective["checkpoint"] == selected["best"]["checkpoint"]
    assert effective["step"] == selected["best"]["step"] and effective["limit"] is None
    for p, expected in (("evaluate.py", "letter/evaluate.py"), ("official_cce.py", "official_cce.py"),
                        ("core.py", "lc_rec/shuffle_v2/core.py")):
        assert native["evaluation_source_sha256"][p] == sha(RAW / "frozen-source/llama_native" / expected)

    tokens = read(RAW / "inputs/added_tokens.json")
    index = read(RAW / "inputs/Instruments.index.json")
    catalog = Counter(tuple(tokens[token] for token in sid) for sid in index.values())
    events = jsonl(LLAMA / "events.jsonl")
    stages, resumes, checkpoints, selections = [], [], [], []
    all_updates, diagnostics = [], Counter()
    best = None
    for boundary in range(64, 385, 64):
        base = boundary - 64
        name = f"train-{boundary:06d}"
        scope = LLAMA / name
        source = read(scope / "identity.json")
        assert source["assets"] == assets and source["schedule"] == schedule and source["trainable"] == identity["trainable"]
        assert source["train_rows"] == identity["train_rows"] and source["cuda_visible"] == route["device"]
        assert len(source["trainable"]) == 450 and {p["dtype"] for p in source["trainable"].values()} == {"torch.float32"}
        assert read(scope / "effective.json") == config
        started = read(scope / "training_started.json")
        assert started["schedule_sha256"] == schedule_hash and started["job_id"] == runner["job_id"]
        assert (started["completed"], started["end"]) == (base, boundary)
        completed = read(scope / "completed.json")
        assert completed["updates"] == boundary and completed["best"] == best
        if base:
            resume = read(scope / "resumed.json")
            assert resume["source"] == checkpoints[-1]["checkpoint"]
            assert resume["consumed"] == {"job_id": runner["job_id"], "route": "llama",
                                         "schedule_sha256": schedule_hash, "windows_consumed": base * 4}
            assert resume["completed"] == base and resume["best"] == best
            assert resume["next_row_indices"] == schedule[base * 4:base * 4 + 4]
            assert resume["optimizer_lr"] == config["lr"]
            resumes.append({"next_segment": boundary, **resume})
        updates = jsonl(scope / "updates.jsonl")
        assert [x["step"] for x in updates] == list(range(base + 1, boundary + 1))
        by_step = {x["step"]: x for x in updates}
        for u in updates:
            step = u["step"]
            assert u["training_row_indices"] == schedule[(step-1)*4:step*4] and len(u["history_lengths"]) == 4
            assert u["groups"] == 4 and u["candidates_per_group"] == 20 and u["gold_weight"] == 20
            assert u["any"] == u["mixed"] + u["one"] and u["zero"] + u["mixed"] + u["one"] == 4
            assert u["mixed"] + 20*u["one"] <= u["hit"] <= 19*u["mixed"] + 20*u["one"]
            assert 0 <= u["invalid"] <= 80 - u["hit"] and 0 <= u["duplicates"] <= 76
            assert u["learning_rate"] == config["lr"] * min(1, step / config["warmup"])
            assert u["parameter_tensors_with_grad"] == 450 and u["optimizer_state_B"] > 0
            assert u["total_loss"] == u["actor"] + config["lambda_ntp"]*u["gold"] + config["beta"]*u["kl"]
            assert all(math.isfinite(u[k]) for k in ("actor", "kl", "gold", "total_loss", "gradient_norm_preclip"))
        all_updates.extend(updates)
        diagnostic = jsonl(scope / "candidates.jsonl")
        group_losses = jsonl(scope / "group_losses.jsonl")
        assert [(g["step"], g["slot"]) for g in diagnostic] == [(s, slot) for s in by_step for slot in range(2)]
        assert [(g["step"], g["row"]) for g in diagnostic] == [(g["step"], g["row"]) for g in group_losses]
        for g in diagnostic:
            u = by_step[g["step"]]
            assert g["row"] == u["training_row_indices"][g["slot"]] and g["history_length"] == u["history_lengths"][g["slot"]]
            candidates = list(map(tuple, g["candidates"]))
            target = tuple(g["target"])
            assert len(candidates) == 20 and target in catalog
            valid = [candidate in catalog for candidate in candidates]
            rewards = [float(ok and candidate == target) for ok, candidate in zip(valid, candidates, strict=True)]
            hits = int(sum(rewards))
            assert valid == g["valid"] and rewards == g["reward"]
            assert all(math.isclose(value, reward - hits/20, abs_tol=5e-8)
                       for value, reward in zip(g["advantages"], rewards, strict=True))
            diagnostics.update(groups=1, candidates=20, sid_hits=hits, invalid=20-sum(valid),
                               duplicates=20-len(set(candidates)), target_collisions=int(catalog[target] > 1),
                               candidate_collision_occurrences=sum(catalog[x] > 1 for x in candidates))

        sel = read(LLAMA / f"selection-{boundary:06d}.json")
        vm = read(LLAMA / f"validation-{boundary:06d}/Normal/metrics.json")
        assert vm == read(LLAMA / f"validation-{boundary:06d}/summary.json")["Normal"]
        assert vm["users"] == 512 and sel["score"] == vm["hit@5"] and sel["previous_best"] == best
        ckpt = f"output/llama/{name}/last.pt"
        assert sel["last"]["sha256"] == artifacts[ckpt]["sha256"]
        assert read(RAW / "checkpoint-stat.json")[ckpt]["size"] == artifacts[ckpt]["bytes"]
        checkpoints.append({**sel["last"], "size": artifacts[ckpt]["bytes"]})
        if best is None or vm["hit@5"] > best["score"]:
            best = {**sel["last"], "score": vm["hit@5"]}
        assert sel["best"] == best
        selections.append(sel)

    assert best == selected["best"] == route["best"] and selected["last"] == route["last"]
    assert checkpoints[-1]["step"] == route["step_at_boundary"] == 384
    labels = [f"{kind}-{n:06d}" for n in range(64, 385, 64) for kind in ("train", "validation")] + ["evaluation"]
    assert [e["label"] for e in events if e["event"] == "stage_started"] == labels
    assert [e["label"] for e in events if e["event"] == "stage_exited"] == labels
    for label in labels:
        opened, closed = [e for e in events if e.get("label") == label and e["event"] in {"stage_started", "stage_exited"}]
        assert opened["event"] == "stage_started" and closed["event"] == "stage_exited" and closed["code"] == 0
        assert Path(opened["argv"][2]).parent.as_posix() == route_snapshot["actual_stage_snapshot"]
        assert opened["effective_env"]["CUDA_VISIBLE_DEVICES"] == route["device"]
        stages.append({"label": label, "started": stamp(opened["unix"]), "ended": stamp(closed["unix"]),
                       "seconds_from_event_timestamps": closed["unix"] - opened["unix"], "exit_code": closed["code"]})
    failures = re.compile(r"traceback \(most recent call last\)|cuda out of memory|OutOfMemoryError|segmentation fault", re.I)
    matches = [{"file": path.name, "line": line} for path in list(LLAMA.glob("*.log"))
               for line in path.read_text().splitlines() if failures.search(line)]
    assert not matches
    fields = ("hit", "any", "mixed", "zero", "one", "invalid", "duplicates")
    totals = {k: sum(u[k] for u in all_updates) for k in fields}
    total_candidates = len(all_updates) * 4 * 20
    all_rows = [{**u, "training_row_indices": json.dumps(u["training_row_indices"]),
                 "history_lengths": json.dumps(u["history_lengths"]), "sid_hit_rate": u["hit"] / 80,
                 "mixed_group_rate": u["mixed"] / 4} for u in all_updates]
    table("llama-training.csv", all_rows)
    (DERIVED / "llama-training.jsonl").write_text("".join(json.dumps(u) + "\n" for u in all_updates))
    elapsed = {k: math.fsum(u[k] for u in all_updates) / len(all_updates)
               for k in ("total_loss", "actor", "kl", "gold", "gradient_norm_preclip", "wall_sec")}
    p = {
        "job_id": runner["job_id"], "execution_commit": request["capture_version"],
        "runner": {k: runner[k] for k in ("status", "exit_code", "started_at", "ended_at", "worker_may_be_live", "cleanup")},
        "route_started": stages[0]["started"], "route_ended": stamp(route["unix"]), "stage_events": stages,
        "route_stage_seconds": route["stage_wall_seconds"], "route_wait_seconds": route["queue_seconds"],
        "training_updates": len(all_updates), "training_windows": len(schedule), "training_candidates": total_candidates,
        "training_counts": totals, "sid_hit_rate": totals["hit"] / total_candidates,
        "invalid_sid_rate": totals["invalid"] / total_candidates, "duplicate_rate": totals["duplicates"] / total_candidates,
        "fraction_groups_with_nonzero_centered_rewards": totals["mixed"] / len(schedule),
        "updates_with_nonzero_centered_rewards": sum(u["mixed"] > 0 for u in all_updates),
        "updates_with_zero_centered_rewards_every_group": sum(u["mixed"] == 0 for u in all_updates),
        "means_over_384_updates": elapsed,
        "logged_diagnostic_slots_0_1_only": dict(diagnostics), "seed42_schedule_sha256": schedule_hash,
        "checkpoint_receipts": checkpoints, "resumes": resumes, "validation_selections": selections,
        "selected_best": best, "selected_last": selected["last"], "matched_runner_receipts": raw_verified,
        "scanned_fatal_log_matches": matches,
    }
    (DERIVED / "llama-training-audit.json").write_text(json.dumps(p, indent=2) + "\n")
    print(json.dumps({k: p[k] for k in ("training_updates", "training_windows", "training_counts",
                                        "sid_hit_rate", "fraction_groups_with_nonzero_centered_rewards")}, indent=2))


if __name__ == "__main__":
    main()
