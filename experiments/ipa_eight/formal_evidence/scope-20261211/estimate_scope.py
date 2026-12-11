"""Reuse the audited IPA estimator for the 74 currently authorized cells."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ipa_dir", type=Path)
    parser.add_argument("observations", type=Path, nargs="+")
    args = parser.parse_args()
    root = args.ipa_dir
    evidence = root / "formal_evidence"
    estimator_path = evidence / "expansion-20261211" / "estimate.py"
    spec = importlib.util.spec_from_file_location("audited_estimator", estimator_path)
    est = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(est)
    prior_path = evidence / "postrun-20261211"
    matrix = est.load(root / "formal_matrix.json")["jobs"]
    observations = sorted((est.load(path) for path in args.observations),
                          key=lambda row: est.epoch(row["started_capture_at"]))
    current = observations[-1]
    cutoff = est.epoch(current["started_capture_at"])
    queue = current["queue"]
    llama_jobs = [job for job in matrix if job["family"] == "llama" and job["method"] in {"PU", "QU"}]
    grid_jobs = [job for job in matrix if job["family"] == "grid"]
    assert len(matrix) == 80 and len(llama_jobs) == 2 and len(grid_jobs) == 72
    with (root / "results" / "matrix.csv").open(newline="", encoding="utf-8") as stream:
        probe = {row["method"]: row for row in csv.DictReader(stream) if row["route"] == "llama"}
    priors = est.load(prior_path / "eta.json")["pu"]
    evaluation = {name: current["e_original"]["conditions"][name]["completed_metric"]["seconds"]
                  for name in est.CONDITIONS}
    llama = est.llama_specs(llama_jobs, observations, queue["jobs"], probe, priors, evaluation, cutoff)
    grid, grid_live = est.grid_specs(grid_jobs, observations, queue,
                                    est.load(prior_path / "grid-phase-durations.json"), cutoff)
    results = {}
    for name, scenario in est.SCENARIOS.items():
        l = est.schedule_llama(llama, cutoff, scenario, queue)
        g = est.schedule_grid(grid, cutoff, scenario)
        times = [l["technical_ready_all"], g["technical_ready_72"]]
        ready = est.times(max(est.epoch(t["utc"]) for t in times)) if all(times) else None
        results[name] = {"llama": l["methods"], "grid": g, "technical_ready_74": ready}
    print(json.dumps({
        "cutoff": est.times(cutoff),
        "observations": [row["started_capture_at"] for row in observations],
        "results": results,
        "llama_inputs": llama,
        "live_grid_proxies": grid_live,
        "scenario_parameters": est.SCENARIOS,
        "assumptions": "Existing timing method and 4/3/2 effective GRID slots. Five-condition E BF16 "
                       "evaluation proxy, adjusted with live PU Normal rows; schedules assume no new "
                       "failures or multi-hour resource interruption. Add any measured handoff wait "
                       "to the affected remaining lane. Estimates cover technical readiness.",
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
