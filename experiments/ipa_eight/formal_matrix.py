"""Derive the authorized IPA formal matrix from the immutable preprobe receipts."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAMEWORKS = ("ed", "causal-ed", "decoder")
DATASETS = ("Beauty", "Instruments", "Toys")
METHODS = ("PU", "QU", "Beam-QU", "Beam-PU", "PF", "QF", "PLU", "QLU")


def build():
    with (HERE / "results/matrix.csv").open(newline="", encoding="utf-8") as stream:
        historical = list(csv.DictReader(stream))
    grid_units = json.loads((HERE / "grid_units.json").read_text())
    expected = [(f"grid-{dataset.lower()}-{framework}-42", "grid", framework, dataset, method)
                for framework in FRAMEWORKS for method in METHODS for dataset in DATASETS]
    expected.extend(("llama-letter-instruments-a0-42", "llama", "llama", "Instruments", method)
                    for method in METHODS)
    jobs = []
    for unit, family, framework, dataset, method in expected:
        matches = [row for row in historical if (row["unit"], row["method"]) == (unit, method)]
        if len(matches) != 1 or matches[0]["status"] != "VERIFIED_PREPROBE":
            raise ValueError(f"Expected exactly one verified historical preprobe for {unit} {method}")
        row = matches[0]
        if (row["seed"], row["route"], row["dataset"]) != ("42", family, dataset):
            raise ValueError(f"Historical preprobe identity mismatch for {unit}")
        assets = grid_units[unit]["assets"] if family == "grid" else None
        if assets is not None and (row["framework"] != framework or grid_units[unit]["seed"] != 42):
            raise ValueError(f"B0 identity mismatch for {unit}")
        jobs.append({
            "id": f"{unit}-{method.lower()}", "unit": unit, "family": family,
            "framework": framework, "dataset": dataset, "seed": 42, "method": method,
            "priority": len(jobs) + 1, "b0_step": assets["checkpoint_step"] if assets else 8240,
            "b0": assets["checkpoint"] if assets else "../experiment_e/llama_assets.json",
            "validation_axis": (f"formal_grid_axes/{dataset.lower()}.json" if assets
                                else "../experiment_e/validation-llama.json"),
            "test_users": int(row["formal_assumed_test_users"]),
            "optimizer_updates": 600 if assets else 384,
            "batch": 16 if assets else 4,
            "group": 10 if assets else 20,
            "preprobe": {key: row[key] for key in ("job", "source_commit", "status", "evidence")},
        })
    budgets = {
        "updates": sum(job["optimizer_updates"] for job in jobs),
        "windows": sum(job["optimizer_updates"] * job["batch"] for job in jobs),
        "candidates": sum(job["optimizer_updates"] * job["batch"] * job["group"] for job in jobs),
    }
    if budgets != {"updates": 46272, "windows": 703488, "candidates": 7157760}:
        raise ValueError(f"Unexpected formal training budgets: {budgets}")
    if len({job["id"] for job in jobs}) != 80:
        raise ValueError("Duplicate formal experiment identity")
    return {"schema": 1, "budgets": budgets, "jobs": jobs}


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, ensure_ascii=False))
