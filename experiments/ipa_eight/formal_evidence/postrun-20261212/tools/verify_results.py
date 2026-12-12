"""Verify merged IPA tables, source bindings, and coverage after raw scoring."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path


CAMPAIGN = Path("/data/bwwu/ipa-eight-20261209/formal-runs/ipa-72-grid-1-pu-20261210")


def load(path):
    return json.loads(path.read_bytes())


def close(observed, expected):
    return math.isclose(observed, expected, rel_tol=1e-14, abs_tol=1e-14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = load(args.results / "final-results.json")
    audits = {row["source_path"]: row for row in load(args.results / "prediction-audit.json")}
    receipts = load(args.results / "receipt-audit.json")
    with (args.results / "final-results.csv").open(encoding="utf-8", newline="") as stream:
        readback = list(csv.DictReader(stream))
    if len(readback) != len(results) or any(
        original.keys() != text_row.keys()
        or any(("" if value is None else str(value)) != text_row[name] for name, value in original.items())
        for original, text_row in zip(results, readback, strict=True)
    ):
        raise ValueError("CSV content differs from JSON")
    queue = load(args.raw / "queue.json")["jobs"]
    complete = {cell for cell, item in queue.items() if item["state"] == "COMPLETE"}
    if set(receipts) != complete or {row["id"] for row in results} != complete:
        raise ValueError("completed cell membership differs among the queue, receipt audits and results")
    b0 = {}
    native_tests = Counter()
    coverage = {}
    for cell in complete:
        path = args.raw / Path(queue[cell]["attempts"][-1]["path"]).relative_to(CAMPAIGN)
        config = load(path / "effective.json")
        asset = config["assets"]
        b0[cell] = asset.get("checkpoint_sha256", asset.get("adapter_model_sha256"))
    values = {(row["id"], row["selection"], row["condition"], row["metric"]): row for row in results}
    if len(values) != len(results):
        raise ValueError("duplicate metric rows")
    missing_b0 = Counter()
    for row in results:
        source = audits[row["source_path"]]
        if (source["status"] != "PASS" or source["id"] != row["id"] or source["validation"]
                or source["prediction_sha256_recomputed"] != row["prediction_sha256"]
                or source["condition"] != row["condition"] or row["users"] != source["unique_users"]):
            raise ValueError(f"prediction source mismatch for {row['id']}")
        metric = row["metric"]
        estimate = source["computed_metrics"].get(metric)
        if row["recomputed_score"] != estimate:
            raise ValueError(f"recomputed metric differs for {row['id']} {metric}")
        if row["b0_score"] is None:
            missing_b0[row["dataset"], row["framework"], row["condition"]] += 1
        elif not close(row["delta_vs_b0"], row["absolute_score"] - row["b0_score"]) or (
                row["b0_checkpoint_sha256"] != b0[row["id"]]):
            raise ValueError(f"B0 identity or delta differs for {row['id']} {metric}")
        if row["shuffle_drop"] is not None:
            normal = values[row["id"], row["selection"], "Normal", metric]["absolute_score"]
            if not close(row["shuffle_drop"], normal - row["absolute_score"]):
                raise ValueError(f"incorrect Shuffle drop for {row['id']} {metric}")
        key = row["id"], row["selection"], row["condition"], row["source_path"]
        native_tests[key[:3]] += 1
        coverage[key] = row["users"]
    for (cell, _, _), count in native_tests.items():
        expected = 5 if cell.startswith("grid-") else 16
        if count != expected:
            raise ValueError(f"wrong metric count for {cell}")
    stats = {}
    for family in ("grid", "llama"):
        for validation in (False, True):
            records = [row for row in audits.values() if row["family"] == family and row["validation"] == validation]
            anomalies = Counter()
            for row in records:
                anomalies.update(row["anomalies"])
            stats[f"{family}-{'validation' if validation else 'test'}"] = {
                "files": len(records),
                "all_catalog_and_axis_checks_passed": all(
                    row["catalog_verified_against_asset"] and row["axis_verified_against_asset_or_frozen_digest"]
                    for row in records
                ),
                "aggregate_max_abs_delta": max(abs(delta) for row in records for delta in row["aggregate_delta"].values()),
                "per_user_max_abs_delta": max(delta for row in records for delta in row["max_per_user_delta"].values()),
                "anomalies": anomalies,
            }
    summary = {
        "status": "PASS",
        "complete_cells": len(complete),
        "logical_test_conditions": len(native_tests),
        "logical_test_user_evaluations": sum(coverage.values()),
        "metric_rows": len(results),
        "missing_B0_metric_rows": {"|".join(key): count for key, count in missing_b0.items()},
        "candidate_and_user_summary": stats,
        "CSV_sha256": hashlib.sha256((args.results / "final-results.csv").read_bytes()).hexdigest(),
        "JSON_sha256": hashlib.sha256((args.results / "final-results.json").read_bytes()).hexdigest(),
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
