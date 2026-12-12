"""Recompute IPA recommendations from frozen prediction rows, using CPU only."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import time


CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")
GRID_METRICS = ("recall@5", "recall@10", "ndcg@5", "ndcg@10")
LETTER_METRICS = (
    "hit@1", "hit@5", "hit@10", "hit@20",
    "ndcg@5", "ndcg@10", "ndcg@20", "mrr@5", "mrr@10", "mrr@20",
    "ItemHit@5", "ItemHit@10", "ItemHit@20", "ItemNDCG@5", "ItemNDCG@10", "ItemNDCG@20",
)
GRID_KEYS = ("user_id", "history_items", "target_item")
LETTER_KEYS = ("row_idx", "user_id", "history_item_ids", "target_item_id", "target")
DISCOUNTS = [1 / math.log2(rank + 2) for rank in range(20)]
LETTER_DISCOUNTS = [1 / math.log(rank + 2, 2) for rank in range(20)]
BITS_TO_DISCOUNTS = {
    (width, mask): sum(DISCOUNTS[k] for k in range(width) if mask & (1 << k))
    for width in (5, 10) for mask in range(1 << width)
}
GRID_BEAMS = set(range(10))
LETTER_BEAMS = list(range(20))
GRID_CATALOGS = {}
LETTER_GROUPS = {}
LETTER_USERS = None
LETTER_ASSET_SHA256 = {
    "index": "33c87e28c52ae367985bdf494cb49d676d181e13a39497b4ad035f46111546dd",
    "inter": "0a11d47791d90483005da93c36d826679e20e4592d1d2b86518d5f56f218e743",
}


def load(path):
    with path.open("rb") as stream:
        return json.load(stream)


def canonical_digest_update(digest, row, keys):
    key = {name: row[name] for name in keys}
    digest.update(json.dumps(key, sort_keys=True, separators=(",", ":")).encode() + b"\n")


def init_assets(asset_dir):
    global LETTER_GROUPS, LETTER_USERS
    for dataset in ("beauty", "instruments", "toys"):
        path = asset_dir / "grid" / f"{dataset}.json"
        if path.is_file():
            items = [tuple(sid) for sid in load(path)]
            GRID_CATALOGS[dataset.capitalize()] = (items, set(items))
    index_file = asset_dir / "letter" / "Instruments.index.json"
    inter_file = asset_dir / "letter" / "Instruments.inter.json"
    for kind, path in (("index", index_file), ("inter", inter_file)):
        if path.is_file() and sha256(path.read_bytes()).hexdigest() != LETTER_ASSET_SHA256[kind]:
            raise ValueError(f"LETTER {kind} file differs from its frozen SHA-256")
    if index_file.is_file():
        item_sids = {str(item): "".join(tokens) for item, tokens in load(index_file).items()}
        LETTER_GROUPS = Counter(item_sids.values())
        if len(item_sids) != 9922 or len(LETTER_GROUPS) != 9897:
            raise ValueError("LETTER index file differs from the expected catalog size")
        if inter_file.is_file():
            LETTER_USERS = []
            for index, (user, seq) in enumerate(load(inter_file).items()):
                target = str(seq[-1])
                LETTER_USERS.append((index, user, list(map(str, seq[-21:-1])), target, item_sids[target]))


def grid_values(row, catalog, anomalies, errors):
    target = tuple(row["target_sid"])
    candidates = [tuple(sid) for sid in row["candidate_sid"]]
    scores = row["scores"]
    valid = row["catalog_valid"]
    if len(target) != 4 or len(candidates) != 10 or any(len(sid) != 4 for sid in candidates):
        raise ValueError("expected exactly ten complete candidate SIDs")
    if len(scores) != 10 or len(valid) != 10 or not all(map(math.isfinite, scores)):
        raise ValueError("expected exactly ten finite scores and catalog flags")
    hex_scores = row["scores_f32le_hex"]
    if len(hex_scores) != 10 or struct.pack("<10f", *scores).hex() != "".join(hex_scores):
        errors.append("score values disagree with saved float32 bytes")
    relevant = [sid == target for sid in candidates]
    positives = sum(relevant)
    anomalies["invalid_complete_sid_candidates"] += valid.count(False)
    duplicates = 10 - len(set(candidates))
    anomalies["duplicate_candidate_occurrences"] += duplicates
    anomalies["users_with_duplicate_candidates"] += int(duplicates > 0)
    anomalies["users_with_multiple_target_slots"] += int(positives > 1)
    anomalies["users_with_score_ties"] += int(len(set(scores)) < 10)
    if catalog is not None:
        items, frozen = catalog
        if target != items[row["target_item"]] or valid != [sid in frozen for sid in candidates]:
            errors.append("catalog flags or target SID disagree with frozen item-to-SID asset")
    result = {}
    for k in (5, 10):
        indexes = row["topk_indices"][str(k)]
        members = set(indexes)
        if len(indexes) != k or len(members) != k or not members <= GRID_BEAMS:
            raise ValueError(f"invalid saved native top-{k} indices")
        ranked_scores = [scores[i] for i in indexes]
        if ranked_scores != sorted(scores, reverse=True)[:k]:
            errors.append(f"native top-{k} indices violate descending scores")
        if k == 5 and any(scores[i] == ranked_scores[-1] for i in GRID_BEAMS - members):
            anomalies["users_with_ties_crossing_top5"] += 1
        mask = sum(1 << rank for rank, i in enumerate(indexes) if relevant[i])
        ideal = min(k, positives)
        result[f"recall@{k}"] = mask.bit_count() / ideal if ideal else 0.0
        result[f"ndcg@{k}"] = (
            BITS_TO_DISCOUNTS[k, mask] / BITS_TO_DISCOUNTS[k, (1 << ideal) - 1] if ideal else 0.0
        )
    return result


def letter_values(row, anomalies, errors):
    if not LETTER_GROUPS:
        raise ValueError("LETTER exact item-to-SID catalog is required for independent CCE")
    candidates = row["candidates"]
    if len(candidates) != 20 or [c["generation_order"] for c in candidates] != LETTER_BEAMS:
        raise ValueError("expected all twenty LETTER candidates in generation order")
    scores = [candidate["sequence_score"] for candidate in candidates]
    if not all(map(math.isfinite, scores)):
        raise ValueError("nonfinite LETTER beam score")
    sids = [candidate["raw_decoded"].rsplit("Response:", 1)[-1].strip().replace(" ", "")
            for candidate in candidates]
    if sids != [candidate["sid"] for candidate in candidates]:
        errors.append("raw decoded LETTER response disagrees with saved SID")
    order = sorted(LETTER_BEAMS, key=scores.__getitem__, reverse=True)
    if order != row["sorted_generation_order"]:
        errors.append("LETTER order disagrees with stable descending sort")
    ranked = [sids[i] for i in order]
    target = row["target"]
    relevance = [int(sid == target) for sid in ranked]
    if relevance != row["relevance"] or row["target_group_size"] != LETTER_GROUPS[target]:
        errors.append("LETTER target relevance or collision size differs")
    groups = [LETTER_GROUPS.get(sid, 0) for sid in ranked]
    anomalies["invalid_complete_sid_candidates"] += groups.count(0)
    anomalies["colliding_sid_candidate_occurrences"] += sum(size > 1 for size in groups)
    anomalies["targets_with_colliding_sid"] += int(LETTER_GROUPS[target] > 1)
    duplicates = 20 - len(set(ranked))
    anomalies["duplicate_candidate_occurrences"] += duplicates
    anomalies["users_with_duplicate_candidates"] += int(duplicates > 0)
    anomalies["users_with_multiple_target_slots"] += int(sum(relevance) > 1)
    anomalies["users_with_score_ties"] += int(len(set(scores)) < 20)
    first = relevance.index(1) if 1 in relevance else 20
    prior_items = sum(max(1, size) for size in groups[:first])
    group = LETTER_GROUPS[target]
    result = {"hit@1": float(first == 0)}
    for k in (5, 10, 20):
        accepted = min(group, max(0, k - prior_items)) if first < 20 else 0
        result[f"hit@{k}"] = float(first < k)
        result[f"ndcg@{k}"] = sum(LETTER_DISCOUNTS[i] for i in range(k) if relevance[i])
        result[f"mrr@{k}"] = 1 / (first + 1) if first < k else 0.0
        result[f"ItemHit@{k}"] = accepted / group
        result[f"ItemNDCG@{k}"] = sum(DISCOUNTS[prior_items:prior_items + accepted]) / group
    return result


def score_file(task, project=None):
    prediction = Path(task["local_path"])
    report = {key: val for key, val in task.items() if key not in ("local_path", "projection_root")}
    if not prediction.is_file():
        return report | {"status": "MISSING", "errors": ["prediction source unavailable"]}
    grid = task["family"] == "grid"
    family_names = GRID_METRICS if grid else LETTER_METRICS
    expected = task["native_metrics"]
    tolerance = 1e-7 if grid else 5e-13
    keys = GRID_KEYS if grid else LETTER_KEYS
    grid_catalog = GRID_CATALOGS.get(task["dataset"]) if grid else None
    if grid and task.get("projection_root"):
        if grid_catalog is None:
            raise ValueError("GRID projection requires the frozen item-to-SID catalog")
        from grid_projection import GridProjection
        project = GridProjection(task, grid_catalog[0], Path(task["projection_root"]))
    digest = sha256()
    axis = sha256()
    seen = set()
    anomalies = Counter()
    totals = dict.fromkeys(family_names, 0.0)
    row_error_count = 0
    errors = []
    delta_by_metric = dict.fromkeys(family_names, 0.0)
    users = 0
    try:
        with prediction.open("rb") as stream:
            for raw in stream:
                digest.update(raw)
                if not raw.endswith(b"\n"):
                    raise ValueError("prediction file ends with an incomplete JSONL record")
                row = json.loads(raw)
                if project is not None:
                    project.observe(row)
                notes = []
                if row["user_id"] in seen:
                    notes.append("repeated user")
                seen.add(row["user_id"])
                canonical_digest_update(axis, row, keys)
                if task.get("validation_axis") is not None:
                    row_expected = task["validation_axis"][users]
                    if any(row[name] != row_expected[name] for name in keys):
                        notes.append("validation user/target/history axis differs from frozen config")
                if grid:
                    values = grid_values(row, grid_catalog, anomalies, notes)
                else:
                    if not task["validation"] and row["row_idx"] != users:
                        notes.append("noncanonical final test row index")
                    if not task["validation"] and LETTER_USERS is not None:
                        if tuple(row[name] for name in keys) != LETTER_USERS[users]:
                            notes.append("final test axis differs from frozen LETTER interactions")
                    values = letter_values(row, anomalies, notes)
                for name, observed in values.items():
                    delta = abs(observed - row["metrics"][name])
                    delta_by_metric[name] = max(delta, delta_by_metric[name])
                    totals[name] += observed
                    if delta > tolerance:
                        notes.append(f"{name} differs from native per-user metric by {delta}")
                if notes:
                    row_error_count += 1
                    if len(errors) < 10:
                        errors.append({"line": users + 1, "notes": notes})
                users += 1
    except (KeyError, ValueError, TypeError, IndexError, OSError) as err:
        errors.append(f"Stopped at line {users + 1}: {err}")
        return report | {"status": "FAILED", "users_read": users, "errors": errors}
    observed_sha256 = digest.hexdigest()
    axis_sha256 = axis.hexdigest()
    if project is not None:
        report["projection"] = project.finish(observed_sha256, axis_sha256)
    if task.get("prediction_sha256") and observed_sha256 != task["prediction_sha256"]:
        errors.append("prediction SHA-256 differs from original receipt")
    if task.get("axis_sha256") and axis_sha256 != task["axis_sha256"]:
        errors.append("test axis differs from original frozen identity")
    if task.get("prediction_bytes") and prediction.stat().st_size != task["prediction_bytes"]:
        errors.append("byte count differs from original receipt")
    if users != expected["users"] or users != len(seen):
        errors.append("prediction coverage differs from expected users or has duplicate users")
    if not grid and expected["candidates"] != users * 20:
        errors.append("LETTER candidate denominator differs from native metrics")
    if not grid:
        for name, value in expected["anomalies"].items():
            if anomalies[name] != value:
                errors.append(f"LETTER count for {name} differs from native metrics")
    if not users:
        return report | {"status": "FAILED", "errors": errors + ["no user rows"]}
    values = {metric: total / users for metric, total in totals.items()}
    aggregate_delta = {metric: values[metric] - expected[metric] for metric in family_names}
    if any(abs(delta) > tolerance for delta in aggregate_delta.values()):
        errors.append("one or more aggregate metrics differ from saved native values")
    anomalies.update({"users": users, "candidate_slots": users * (10 if grid else 20)})
    return report | {
        "status": "FAILED" if errors else "PASS",
        "computed_metrics": values, "aggregate_delta": aggregate_delta,
        "max_per_user_delta": delta_by_metric, "row_error_count": row_error_count,
        "users_read": users, "unique_users": len(seen), "anomalies": dict(anomalies),
        "prediction_sha256_recomputed": observed_sha256, "ordered_axis_sha256_recomputed": axis_sha256,
        "catalog_verified_against_asset": bool(grid_catalog) if grid else bool(LETTER_GROUPS),
        "axis_verified_against_asset_or_frozen_digest": bool(
            task.get("axis_sha256") or task.get("validation_axis") or (not grid and LETTER_USERS)
        ),
        "errors": errors,
    }


def safe_campaign_path(path, raw, campaign):
    return raw / Path(path).relative_to(campaign)


def file_task(job, selection, name, stage, campaign, raw, validation_axis=None):
    grid = job["family"] == "grid"
    source = stage["predictions"]["path"] if grid else stage["predictions"]
    record = {
        "id": job["id"], "family": job["family"], "dataset": job["dataset"],
        "framework": job["framework"], "method": job["method"], "seed": job["seed"],
        "condition": name, "selection": selection, "validation": selection == "validation",
        "source_path": source, "local_path": str(safe_campaign_path(source, raw, campaign)),
        "native_metrics": stage["metrics"] if grid else stage["metrics"][name],
    }
    if grid:
        record.update(prediction_sha256=stage["predictions"]["sha256"],
                      prediction_bytes=stage["predictions"]["bytes"],
                      axis_sha256=stage.get("axis", {}).get("identity"))
    if validation_axis is not None:
        record["validation_axis"] = validation_axis
    return record


def inspect_job(job, item, raw, campaign):
    latest = item["attempts"][-1]
    attempt = safe_campaign_path(latest["path"], raw, campaign)
    result = load(attempt / "result.json")
    grid = job["family"] == "grid"
    if (latest["exit_code"] != 0 or latest.get("result", "COMPLETE") != "COMPLETE"
            or result["status"] != "COMPLETE" or result["id"] != job["id"]):
        raise ValueError("worker/prediction result identity or terminal exit mismatch")
    config = load(attempt / "effective.json")
    validation_steps = [100, 200, 300, 400, 500, 600] if grid else [64, 128, 192, 256, 320, 384]
    updates, windows = (600, 9600) if grid else (384, 1536)
    actual = (result["steps"], result["windows"]) if grid else (result["updates"], result["training_windows"])
    if actual != (updates, windows):
        raise ValueError("unexpected training step or window count")
    selection = result["selection"] if grid else result["selected"]
    validations = selection["validations"]
    steps = [record["step"] if grid else record["checkpoint"]["step"] for record in validations]
    if steps != validation_steps:
        raise ValueError("validation checkpoints differ from the fixed schedule")
    best_index = max(range(len(steps)), key=lambda i: validations[i]["score"])
    expected_best = validations[best_index]
    best = selection["best"]
    best_step = best["step"]
    if best_step != steps[best_index] or not math.isclose(best["score"], expected_best["score"], abs_tol=1e-15):
        raise ValueError("chosen checkpoint differs from earliest maximum validation")
    metric = "recall@5" if grid else "hit@5"
    if config["select_metric"] != metric:
        raise ValueError("wrong configured selection metric")
    for validation in validations:
        values = validation["metrics"] if grid else validation["metrics"]["Normal"]
        if values[metric] != validation["score"] or values["users"] != 512:
            raise ValueError("validation selection score or user denominator differs")
    tasks = []
    rows = []
    val_axis = config.get("validation_axis")
    for i, stage in enumerate(validations):
        task = file_task(job, "validation", "Normal", stage, campaign, raw, val_axis)
        task["step"] = steps[i]
        tasks.append(task)
    if grid:
        if (result["step_zero"]["sha256"] != config["assets"]["checkpoint_sha256"]
                or result["step_zero"]["step"] != job["b0_step"]):
            raise ValueError("actual GRID initialization differs from the configured B0")
        aliases = result["evaluation_aliases"]
        expected_aliases = {"best": "best", "last": "best" if best_step == 600 else "last"}
        if aliases != expected_aliases or set(result["evaluation"]) != set(aliases.values()):
            raise ValueError("test checkpoint aliasing differs from expected best/last semantics")
        for physical, test in result["evaluation"].items():
            step = best_step if physical == "best" else 600
            if test["step"] != step or set(test["conditions"]) != set(CONDITIONS):
                raise ValueError("test condition coverage or checkpoint step differs")
            for name, stage in test["conditions"].items():
                if stage["checkpoint"] != test["checkpoint"] or stage["condition"] != name:
                    raise ValueError("test condition receipt linked to a different weight or operation")
                if stage["axis"] != config["test_axis"] or stage["metrics"]["users"] != job["test_users"]:
                    raise ValueError("test condition receipt differs from the configured test axis")
                task = file_task(job, physical, name, stage, campaign, raw)
                native_stage = Path(task["local_path"]).parent / "result.json"
                if load(native_stage) != stage:
                    raise ValueError("standalone GRID condition receipt differs from terminal result")
                task["step"] = step
                tasks.append(task)
                rows.extend(
                    task | {"selection": logical, "physical_selection": physical,
                            "checkpoint_sha256": test["checkpoint"]["sha256"]}
                    for logical in aliases if aliases[logical] == physical
                )
    else:
        if set(result["test"]) != set(CONDITIONS):
            raise ValueError("LETTER final test does not have all five conditions")
        for name, stage in result["test"].items():
            task = file_task(job, "best", name, stage, campaign, raw)
            task["step"] = best_step
            if (stage["request"]["checkpoint"]["sha256"] != best["sha256"]
                    or task["native_metrics"]["users"] != job["test_users"]
                    or load(Path(task["local_path"]).parent / "metrics.json") != task["native_metrics"]):
                raise ValueError("LETTER test checkpoint differs from selected validation checkpoint")
            tasks.append(task)
            rows.append(task | {"physical_selection": "best", "checkpoint_sha256": best["sha256"]})
    return tasks, rows, {"state": "COMPLETE", "attempt": latest["path"],
                         "attempt_count": len(item["attempts"]), "best_step": best_step,
                         "selection_metric": metric, "validation_steps": steps,
                         "validation_scores": [record["score"] for record in validations],
                         "updates": updates, "training_windows": windows,
                         "queue_attempt_result": latest.get("result"),
                         "result_sha256": sha256((attempt / "result.json").read_bytes()).hexdigest()}


def csv_file(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)


def json_file(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def finalize(rows, audits, baseline, output):
    results = []
    condition_values = {(row["id"], row["selection"], row["condition"]): row for row in rows}
    for row in rows:
        audit = audits.get(row["source_path"], {})
        own_normal = condition_values[(row["id"], row["selection"], "Normal")]["native_metrics"]
        unit = (row["dataset"], row["framework"])
        matched = baseline.get("|".join(unit), {})
        comparison = matched.get(row["condition"], {})
        b0 = comparison.get("metrics", {})
        b0_normal = matched.get("Normal", {}).get("metrics", {})
        summary = {key: row[key] for key in ("id", "family", "dataset", "framework", "method",
                   "seed", "selection", "physical_selection", "step", "condition",
                   "checkpoint_sha256", "source_path")}
        summary.update(
            users=row["native_metrics"]["users"], prediction_audit=audit.get("status", "NOT_RUN"),
            prediction_sha256=audit.get("prediction_sha256_recomputed", row.get("prediction_sha256")),
            b0_source=comparison.get("source"), b0_checkpoint_sha256=comparison.get("checkpoint_sha256"),
        )
        analysis_metrics = list(GRID_METRICS) + ["loss"] if row["family"] == "grid" else LETTER_METRICS
        for metric in analysis_metrics:
            score = row["native_metrics"][metric]
            normal = own_normal.get(metric)
            link = b0.get(metric)
            link_normal = b0_normal.get(metric)
            original_drop = None if row["condition"] == "Normal" or normal is None or metric == "loss" else normal - score
            original_relative = None if original_drop is None or not normal else original_drop / normal
            b0_drop = None if original_drop is None or link is None or link_normal is None else link_normal - link
            b0_relative = None if b0_drop is None or not link_normal else b0_drop / link_normal
            comparison_result = {
                "metric": metric, "absolute_score": score,
                "recomputed_score": audit.get("computed_metrics", {}).get(metric),
                "b0_score": link, "delta_vs_b0": None if link is None else score - link,
                "relative_change_vs_b0": None if not link else (score - link) / link,
                "shuffle_drop": original_drop, "relative_shuffle_drop": original_relative,
                "b0_shuffle_drop": b0_drop, "b0_relative_shuffle_drop": b0_relative,
                "delta_shuffle_drop_vs_b0": None if b0_drop is None else original_drop - b0_drop,
            }
            results.append(summary | comparison_result)
    csv_file(output / "final-results.csv", results)
    json_file(output / "final-results.json", results)


def collect_scores(input_files, raw, assets, workers, wait_seconds):
    """Start CPU recomputation when captured bytes become available locally."""
    with ProcessPoolExecutor(max_workers=workers, initializer=init_assets,
                             initargs=(assets,)) as executor:
        deadline = time.monotonic() + wait_seconds
        pending = dict(input_files)
        current = {}
        loaded_captures = set()
        source_captures = {}
        audits = {}
        while pending or current:
            for capture in raw.glob("capture-*.json"):
                if capture in loaded_captures:
                    continue
                try:
                    contents = load(capture)
                    entries = contents.get("files", {})
                    source_captures.update({
                        row["source"]: row for row in entries.values()
                        if "source" in row and "sha256" in row and not row.get("changed_while_read")
                    })
                    loaded_captures.add(capture)
                except (ValueError, OSError):
                    continue
            for source, task in list(pending.items()):
                if len(current) >= 4 * workers:
                    break
                capture = source_captures.get(source)
                if capture:
                    task = task | {
                        "capture_sha256": capture["sha256"],
                        "prediction_sha256": task.get("prediction_sha256") or capture["sha256"],
                        "prediction_bytes": task.get("prediction_bytes") or capture["bytes"],
                    }
                candidate = Path(task["local_path"])
                try:
                    ready = candidate.stat().st_size == task.get("prediction_bytes")
                except FileNotFoundError:
                    ready = False
                if ready or time.monotonic() >= deadline:
                    future = executor.submit(score_file, task)
                    current[future] = source
                    del pending[source]
            if current:
                finished, _ = wait(current, timeout=1, return_when=FIRST_COMPLETED)
                for future in finished:
                    source = current.pop(future)
                    result = future.result()
                    result.pop("validation_axis", None)
                    audits[source] = result
                    if len(audits) % 50 == 0 or len(audits) == len(input_files):
                        print(f"Recomputed {len(audits)}/{len(input_files)} distinct prediction files", flush=True)
            elif pending:
                time.sleep(1)
    return {source: audits[source] for source in input_files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--assets", type=Path, help="Root containing grid/ and letter/ catalogs")
    parser.add_argument("--source-root", type=Path, help="Source of prediction rows at original campaign-relative paths")
    parser.add_argument("--project", type=Path, help="Write full GRID candidate evidence projection")
    parser.add_argument("--family", choices=("grid", "llama"))
    parser.add_argument("--dataset", choices=("Beauty", "Toys", "Instruments"))
    parser.add_argument("--precomputed", type=Path, nargs="+", help="Merge existing full raw scoring receipts")
    parser.add_argument("--campaign", default="/data/bwwu/ipa-eight-20261209/formal-runs/ipa-72-grid-1-pu-20261210")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", help="Only inspect this one exact cell ID")
    parser.add_argument("--receipts-only", action="store_true")
    parser.add_argument("--wait-seconds", default=0, type=int)
    args = parser.parse_args()
    queue = load(args.queue or args.raw / "queue.json")
    queue = queue.get("queue", queue)
    matrix = load(args.matrix or args.raw / "matrix.json")
    inputs = []
    final_rows = []
    inspection = {}
    for job in matrix["jobs"]:
        if args.only and job["id"] != args.only:
            continue
        if ((args.family and job["family"] != args.family)
                or (args.dataset and job["dataset"] != args.dataset)):
            continue
        item = queue["jobs"][job["id"]]
        if item["state"] != "COMPLETE":
            continue
        try:
            tasks, rows, terminal = inspect_job(job, item, args.raw, args.campaign)
            inputs.extend(tasks)
            final_rows.extend(rows)
            inspection[job["id"]] = terminal
        except (ValueError, KeyError, TypeError, IndexError, OSError) as err:
            inspection[job["id"]] = {"state": "RECEIPTS_FAILED", "detail": str(err)}
    args.output.mkdir(parents=True, exist_ok=True)
    input_files = {}
    for task in inputs:
        source = task["source_path"]
        if args.source_root:
            task["local_path"] = str(safe_campaign_path(source, args.source_root, args.campaign))
        if args.project:
            task["projection_root"] = str(args.project)
        input_files[source] = task
    audits = {}
    if args.precomputed:
        for path in args.precomputed:
            for prior in load(path):
                source = prior["source_path"]
                task = input_files[source]
                for key in ("id", "family", "condition", "step", "native_metrics"):
                    if prior[key] != task[key]:
                        raise ValueError(f"Scoring receipt {path} does not match {key} of {source}")
                if task.get("prediction_sha256") and prior.get("prediction_sha256") != task["prediction_sha256"]:
                    raise ValueError(f"Scoring receipt {path} does not match prediction SHA-256 for {source}")
                if source in audits:
                    raise ValueError(f"Duplicate scoring receipt for {source}")
                audits[source] = prior
        if input_files.keys() != audits.keys():
            raise ValueError(f"Missing full scoring receipts for {len(input_files.keys() - audits.keys())} inputs")
    elif not args.receipts_only:
        audits = collect_scores(input_files, args.raw, args.assets or args.raw / "assets",
                                args.workers, args.wait_seconds)
    json_file(args.output / "receipt-audit.json", inspection)
    json_file(args.output / "prediction-audit.json", list(audits.values()))
    baseline = load(args.baseline) if args.baseline else {}
    finalize(final_rows, audits, baseline, args.output)
    errors = Counter(item["state"] for item in inspection.values())
    test_states = Counter(row["status"] for row in audits.values() if not row["validation"])
    val_states = Counter(row["status"] for row in audits.values() if row["validation"])
    summary = {"receipt_states": errors, "unique_physical_test_file_states": test_states,
               "unique_validation_file_states": val_states, "logical_test_conditions": len(final_rows)}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    json_file(args.output / "audit-summary.json", summary)
    return int(errors.get("RECEIPTS_FAILED", 0) > 0 or any(
        row["status"] != "PASS" for row in audits.values()
    ))


if __name__ == "__main__":
    raise SystemExit(main())
