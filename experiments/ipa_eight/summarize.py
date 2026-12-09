"""Verify every bounded probe record and write full-matrix results and cost estimates."""

import argparse
import csv
from collections import Counter
import json
import math
from pathlib import Path

from .config import CONDITIONS, METHODS, read_json, units


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def close(actual, expected, label, tolerance=2e-6):
    require(math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance),
            f"{label}: {actual} differs from {expected}")


def verify_candidate(record, method_name, group, catalog):
    method = METHODS[method_name]
    target = tuple(record["target"])
    candidates = list(map(tuple, record["candidates"]))
    require(len(candidates) == group and all(len(row) == 4 for row in candidates), "candidate shape")
    require(len(target) == 4 and target in catalog, "target outside the bound catalog")
    require(len(record["old_logp"]) == group and all(
        len(path) == 4 and all(math.isfinite(value) and value <= 1e-6 for value in path)
        for path in record["old_logp"]), "invalid token-level old log-probability")
    if method.beam:
        scores = [math.fsum(path) for path in record["old_logp"]]
        require(len(candidates) == len(set(candidates)), "beam repeated a complete path")
        require(all(a >= b - 1e-5 for a, b in zip(scores, scores[1:])), "beam cumulative score order")
    matches = [tuple(a == b for a, b in zip(row, target, strict=True)) for row in candidates]
    valid = [row in catalog for row in candidates]
    exact = [all(match) for match in matches]
    require(record["valid"] == valid and record["exact"] == exact, "valid or exact bit differs")
    weights = (4, 3, 2, 1) if method.front_weighted else (1, 1, 1, 1)
    denominator = sum(weights)
    pieces = [[int(is_valid and (all(match[:i+1]) if method.prefix else match[i])) * w
               for i, w in enumerate(weights)] for is_valid, match in zip(valid, matches, strict=True)]
    rewards = [sum(row) for row in pieces]
    average = sum(rewards) / group
    col_mean = [sum(col) / group for col in zip(*pieces, strict=True)]
    for i, (reward, coefficient) in enumerate(zip(record["reward"], record["actor_coefficients"], strict=True)):
        require(len(coefficient) == 4, "actor coefficient shape")
        close(reward, rewards[i] / denominator, "reward")
        for j, actual in enumerate(coefficient):
            expected = (pieces[i][j] - col_mean[j]) if method.local else (rewards[i] - average) / denominator
            close(actual, expected, "actor coefficient")
    zero = all(abs(value) < 1e-7 for row in record["actor_coefficients"] for value in row)
    return sum(exact), sum(valid), group - len(set(candidates)), int(zero)


def verify_evaluation(path, config, catalog):
    evaluation = read_json(path / "evaluation.json")
    normal = read_json(path / "validation.json")
    require(set(evaluation) == set(CONDITIONS) and set(normal) == {"Normal"}, "five eval conditions")
    limit = config["evaluation_rows"]
    if config["route"] == "llama":
        require(normal["Normal"] == evaluation["Normal"], "LLaMA validation differs from shared Normal")
        axis = read_json(path / "evaluation" / "ipa_validation_axis.json")
        require(set(axis["conditions_verified"]) == set(CONDITIONS), "missing LLaMA axis verification")
    identities = []
    disturbances = {}
    for condition in CONDITIONS:
        if config["route"] == "grid":
            records = lines(path / "evaluation" / (condition + ".jsonl"))
            keys = ("user_id", "history_items", "target_item", "target_sid")
            disturbances[condition] = [rec["shuffle_source_positions"] for rec in records]
            for record in records:
                require(len(record["candidate_sid"]) == len(record["scores"]) == 10, "GRID eval beam")
                require(record["catalog_valid"] == [tuple(sid) in catalog for sid in record["candidate_sid"]],
                        "GRID eval catalog-valid mismatch")
        else:
            records = lines(path / "evaluation" / condition / "predictions.jsonl")
            keys = ("row_idx", "user_id", "history_item_ids", "target")
            disturbances[condition] = [rec["shuffle"]["groups"] for rec in records]
            require(all(len(rec["candidates"]) == 20 for rec in records), "LLaMA eval beam")
        require(len(records) == evaluation[condition]["users"] == limit, "validation count mismatch")
        for metric in records[0]["metrics"]:
            expected = math.fsum(record["metrics"][metric] for record in records) / limit
            close(evaluation[condition][metric], expected, f"{condition}/{metric}")
        identity = [tuple(record[key] for key in keys) for record in records]
        if identities:
            require(identities == identity, "evaluation conditions saw different identities")
        identities = identity
    if config["route"] == "grid":
        records = lines(path / "validation" / "Normal.jsonl")
        require(len(records) == config["validation_rows"] == normal["Normal"]["users"],
                "GRID Normal validation count")
        if limit == config["validation_rows"]:
            require(records == lines(path / "evaluation" / "Normal.jsonl"), "GRID Normal validation replay")
    return evaluation, (identities, disturbances)


def verify_method(attempt, unit_path, method, unit, catalog):
    path = unit_path / method
    config = read_json(path / "effective.json")
    identity = read_json(unit_path / "identity.json")
    updated = lines(path / "updates.jsonl")
    candidates = lines(path / "candidates.jsonl")
    losses = lines(path / "group_losses.jsonl")
    train = read_json(path / "training_complete.json")
    resumed = read_json(path / "resumed.json")
    params = read_json(path / "parameters.json")
    request = read_json(attempt / "runner" / "request.json")
    require(config["method"] == method and config["seed"] == unit["seed"], "method or B0 seed differs")
    require(config["source_commit"] == identity["source_commit"] == request["capture_version"],
            "source commit differs")
    require(request["job_id"] == identity["job_id"] == resumed["cursor"]["job_id"], "job IDs differ")
    require(not (path / "failure.txt").exists(), "method failure file present")
    require([entry["step"] for entry in updated] == [1, 2] and train["updates"] == 2, "updates incomplete")
    for step in (1, 2):
        checkpoint = read_json(path / f"checkpoint-{step}.json")
        require(checkpoint["step"] == step and checkpoint["bytes"] > 0
                and len(checkpoint["sha256"]) == 64, "invalid checkpoint receipt")
        containing = resumed if step == 1 else train
        require(checkpoint == containing["checkpoint"], "checkpoint identity differs between receipts")
    require(resumed["exact_parameter_optimizer_rng_readback"] and resumed["cursor"]["windows_consumed"] == config["batch"]
            and resumed["next_indices"] == identity["schedule"][1], "restore or resumed cursor")
    require(params["changed"] and params["frozen_tensor_version_counters_unchanged"], "parameter audit failed")
    ref = params["reference"]
    if config["route"] == "grid":
        require(ref["reference_start_sha256"] == ref["reference_end_sha256"]
                == identity["assets"]["reference_state_sha256"] and not ref["reference_grad_tensors"]
                and not ref["reference_trainable_parameters"] and ref["reference_eval_mode"],
                "GRID reference audit failed")
    else:
        require(ref["reference_initial_sha256"] == ref["reference_final_sha256"]
                == identity["assets"]["reference_initial_trainables_sha256"]
                and ref["reference_calls"] >= 2 * config["batch"], "LLaMA reference audit failed")
    require(len(candidates) == len(losses) == 2 * config["batch"], "incomplete training group evidence")
    for step, update in enumerate(updated, 1):
        expected_indices = identity["schedule"][step - 1]
        require(update["training_row_indices"] == expected_indices, "training schedule differs")
        require(update["groups"] == config["batch"] and update["candidates_per_group"] == config["group"],
                "batch/G differs")
        require(not update["frozen_tensors_with_grad"]
                and update["trainable_tensors_with_grad"] == params["trainable_tensors"], "gradient tensor counts")
        require(update["max_abs_ratio_delta"] <= config["replay_ratio_tolerance"], "candidate replay tolerance")
        close(update["lr"], config["lr"] * min(1, step / config["warmup"]), "warmup LR", 1e-12)
        groups = [row for row in candidates if row["step"] == step]
        group_losses = [row for row in losses if row["step"] == step]
        require([row["row_index"] for row in groups] == [row["row_index"] for row in group_losses]
                == expected_indices, "group evidence window identity differs")
        counts = [verify_candidate(row, method, config["group"], catalog) for row in groups]
        for key, total in zip(("exact", "valid", "duplicates", "zero_coefficient_groups"),
                              map(sum, zip(*counts, strict=True)), strict=True):
            require(update[key] == total, f"training diagnostic {key} differs")
        for key in ("actor", "forward_kl", "gold_ntp"):
            close(update[key], math.fsum(row[key] for row in group_losses) / config["batch"], key)
        close(update["total_loss"], update["actor"] + config["beta"] * update["forward_kl"]
              + config["lambda_ntp"] * update["gold_ntp"], "total loss")
    evaluation, eval_axis = verify_evaluation(path, config, catalog)
    return config, identity, updated, evaluation, eval_axis


def costs(attempt, unit_path, method, config, identity, updated, evaluation):
    path = unit_path / method
    stages = lines(path / "stages.jsonl")
    by_name = {}
    for entry in stages:
        require(entry["ok"], f"unfinished phase {entry['stage']}")
        by_name.setdefault(entry["stage"], []).append(entry["wall_sec"])
    startup, = lines(unit_path / "stages.jsonl")
    grid = config["route"] == "grid"
    total_updates, validate_every, validation_rows = (600, 100, 512) if grid else (384, 64, 512)
    test_users = ({"Beauty": 22363, "Instruments": 27530, "Toys": 19412}[config["dataset"]]
                  if grid else 24772)
    batch = config["batch"]
    step1, step2 = [entry["wall_sec"] for entry in updated]
    minimum, maximum = sorted((step1, step2))
    native_load = 0.0
    if grid:
        normal_sec = sum(by_name["normal_validation"])
        five_sec = sum(by_name["five_condition_evaluation"])
        # GRID evaluates in batches of eight; small profile measured one four-user batch.
        normal_bounds = [normal_sec * math.ceil(validation_rows / 8),
                         normal_sec * validation_rows / config["validation_rows"]]
        five_bounds = [five_sec * math.ceil(test_users / 8),
                       five_sec * test_users / config["evaluation_rows"]]
    else:
        five_sec = sum(metrics["seconds"] for metrics in evaluation.values())
        normal_sec = evaluation["Normal"]["seconds"]
        native_load = read_json(path / "evaluation" / "effective_eval.json")["load_seconds"]
        per_condition_bounds = {}
        for condition in CONDITIONS:
            users = lines(path / "evaluation" / condition / "predictions.jsonl")
            times = [entry["generation_seconds"] for entry in users]
            rest_per_user = max(0.0, evaluation[condition]["seconds"] - math.fsum(times)) / len(users)
            per_condition_bounds[condition] = [min(times) + rest_per_user, max(times) + rest_per_user]
        normal_bounds = [rate * validation_rows for rate in per_condition_bounds["Normal"]]
        five_bounds = [math.fsum(rates) * test_users for rates in zip(*per_condition_bounds.values(), strict=True)]
    save_seconds = max(by_name["save_checkpoint"])
    resume_seconds = sum(by_name["reload_checkpoint"])
    checkpoint_events = total_updates // validate_every
    # LLaMA E unloads train before native BF16 generation and reloads each segment.
    loads = startup["wall_sec"] + checkpoint_events * save_seconds
    if not grid:
        loads += (checkpoint_events - 1) * (startup["wall_sec"] + resume_seconds)
        loads += (checkpoint_events + 1) * native_load
    total_bounds = [loads + total_updates * seconds + checkpoint_events * valid + final
                    for seconds, valid, final in zip((minimum, maximum), normal_bounds, five_bounds, strict=True)]
    memory = [entry["peak_reserved_B"] for entry in stages] + [startup["peak_reserved_B"]]
    intervals = [(stage["start_unix"], stage["start_unix"] + stage["wall_sec"]) for stage in stages]
    gpu_samples = [sample for sample in lines(attempt / "run" / "gpu.jsonl")
                   if any(start <= sample["unix"] <= end for start, end in intervals)]
    occupied, process = [], []
    for sample in gpu_samples:
        occupied.extend(int(g["memory.used"]) for g in sample["devices"]
                        if g["uuid"] == identity["cuda_visible_devices"])
        process.extend(int(p["used_memory"]) for p in sample["apps"]
                       if p["gpu_uuid"] == identity["cuda_visible_devices"] and int(p["pid"]) == sample["pid"])
    memory.extend(record.get("allocator_peak_reserved_bytes", 0) for record in evaluation.values())
    gpu_id = identity["cuda_visible_devices"]
    queue = lines(attempt / "run" / "queue.jsonl")
    wait = (next(event["unix"] for event in queue if event["event"] == "gpu_lease_acquired")
            - next(event["unix"] for event in queue if event["event"] == "waiting_for_gpu_lease"))
    return {
        "gpu_uuid": gpu_id, "batch": batch, "group": config["group"],
        "step1_wall_s": step1, "step2_wall_s": step2, "step2_windows_per_s": batch / step2,
        "b0_load_s": startup["wall_sec"], "validation_4_s": normal_sec, "five_conditions_4_s": five_sec,
        "native_eval_load_s": native_load, "save_s": save_seconds, "resume_s": resume_seconds,
        "peak_torch_reserved_gib": max(memory) / (1024 ** 3),
        "peak_sampled_board_mib": max(occupied, default=None),
        "peak_sampled_worker_mib": max(process, default=None),
        "method_gpu_samples": len(gpu_samples), "queue_wait_job_s": wait,
        "formal_assumed_updates": total_updates, "formal_assumed_eval_interval": validate_every,
        "formal_assumed_validation_users": validation_rows, "formal_assumed_test_users": test_users,
        "formal_valid_once_hour_low": normal_bounds[0] / 3600,
        "formal_valid_once_hour_high": normal_bounds[1] / 3600,
        "formal_five_once_hour_low": five_bounds[0] / 3600,
        "formal_five_once_hour_high": five_bounds[1] / 3600,
        "formal_wall_hour_low": total_bounds[0] / 3600, "formal_wall_hour_high": total_bounds[1] / 3600,
        "formal_extra_distinct_last_hour_low": (five_bounds[0] + native_load) / 3600,
        "formal_extra_distinct_last_hour_high": (five_bounds[1] + native_load) / 3600,
    }


def load_catalog(path, unit):
    if unit["route"] == "llama":
        payload = read_json(path / "llama-letter-instruments-a0-42.json")
        return {tuple(tokens) for _, _, tokens in payload["items"]}
    payload = read_json(path / f"{unit['dataset'].lower()}.json")
    return {tuple(sid) for sid in payload["sids"]}


def summarize(raw, catalogs, output):
    inventory = units()
    require(len(inventory) == 13, "13 B0 units required")
    attempts = sorted(path for path in raw.iterdir() if (path / "manifest.json").is_file())
    rows = []
    paired_axes = {}
    bindings = {}
    coverage = []
    for unit_name, unit in inventory.items():
        for method in METHODS:
            result = {"unit": unit_name, "route": unit["route"], "dataset": unit["dataset"],
                      "framework": unit["framework"], "seed": unit["seed"], "method": method}
            if unit.get("blocked"):
                rows.append(dict(result, status="ASSET_BLOCKED", reason=unit["blocked"]))
                continue
            reasons = []
            passed = False
            for attempt in reversed(attempts):
                unit_path = attempt / "run" / unit_name
                if not unit_path.is_dir():
                    continue
                method_path = unit_path / method
                request = read_json(attempt / "runner" / "request.json")
                if not method_path.is_dir() and "--methods" in request["argv"] and method not in request["argv"][
                        request["argv"].index("--methods") + 1:]:
                    continue
                try:
                    catalog = load_catalog(catalogs, unit)
                    config, identity, updated, evaluation, eval_axis = verify_method(
                        attempt, unit_path, method, unit, catalog)
                    if unit_name in paired_axes and paired_axes[unit_name] != eval_axis:
                        raise ValueError("method uses a mismatched validation axis or Shuffle realization")
                    cost = costs(attempt, unit_path, method, config, identity, updated, evaluation)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    reasons.append(f"{attempt.name}: {error}")
                    continue
                paired_axes[unit_name] = eval_axis
                bindings.setdefault(unit_name, {})[attempt.name] = identity
                coverage.append({
                    "unit": unit_name, "method": method, "job": attempt.name,
                    "source_commit": config["source_commit"], "effective": config,
                    "updates": updated, "validation": read_json(method_path / "validation.json"),
                    "evaluation": evaluation, "saved": read_json(method_path / "training_complete.json"),
                    "resumed": read_json(method_path / "resumed.json"),
                    "parameter_audit": read_json(method_path / "parameters.json"),
                    "raw_evidence": str(method_path.relative_to(raw)),
                })
                rows.append(dict(result, status="VERIFIED_PREPROBE", job=attempt.name,
                                 source_commit=config["source_commit"],
                                 evidence=str(method_path.relative_to(raw)),
                                 candidate_total=sum(x["groups"] * x["candidates_per_group"] for x in updated),
                                 exact_total=sum(x["exact"] for x in updated),
                                 zero_coefficient_groups=sum(x["zero_coefficient_groups"] for x in updated),
                                 replay_max=max(x["max_abs_ratio_delta"] for x in updated),
                                 other_attempt_findings=reasons, **cost))
                passed = True
                break
            if not passed:
                rows.append(dict(result, status="FAILED_OR_INCOMPLETE" if reasons else "NOT_OBSERVED",
                                 reason="; ".join(reasons)))
    require(len(rows) == 104, "104 method configurations required")
    counts = dict(Counter(row["status"] for row in rows))
    output.mkdir(exist_ok=True, parents=True)
    (output / "matrix.json").write_text(json.dumps({"counts": counts, "rows": rows}, indent=2, allow_nan=False) + "\n")
    (output / "b0-bindings.json").write_text(json.dumps(bindings, indent=2, allow_nan=False) + "\n")
    with (output / "verified-coverage.jsonl").open("w") as stream:
        for record in coverage:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "matrix.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("catalogs", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    summarize(args.raw, args.catalogs, args.output)
