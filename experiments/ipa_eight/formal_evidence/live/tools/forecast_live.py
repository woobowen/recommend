"""Extend the already reviewed ETA calculator with the observed release timeline."""
import argparse
from datetime import timedelta
import importlib.util
import json
from pathlib import Path
import statistics

SUPPORT = Path(__file__).resolve().parent
WORK = Path("/home/addaswsw/recommend-worktrees/ipa-formal-20261210")
FORECAST = WORK / "experiments/ipa_eight/formal_evidence/verification/forecast_evidence.py"
MATRIX = WORK / "experiments/ipa_eight/results/matrix.csv"


def load_forecast(path):
    spec = importlib.util.spec_from_file_location("reviewed_forecast", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_bytes())


def row_rates(samples, completed_at, parse):
    histories = {}
    for sample in samples:
        time = parse(sample["started_at"])
        for name, job in sample["work"].items():
            test = job["test"]
            if not test:
                continue
            rows = sum(value["users"] if value["complete"] else value["complete_lines"]
                       for value in test.values())
            histories.setdefault(name, []).append((min(time, completed_at.get(name, time)), rows))
    rates = {}
    for cell, points in histories.items():
        if len(points) < 2:
            continue
        start, end = points[0], points[-1]
        interval = (end[0] - start[0]).total_seconds()
        if interval > 0 and end[1] > start[1]:
            rates[cell] = {"from": start[0].isoformat(), "through": end[0].isoformat(),
                           "additional_predictions": end[1] - start[1],
                           "predictions_per_second": (end[1] - start[1]) / interval}
    return rates


def calibrated_central(cells, observed_rates, measured):
    """Blend live full-evaluator results with the historical GRID midpoint."""
    train_ratios = [stats["median_seconds"] / float(cells[job]["step2_wall_s"])
                    for job, stats in measured.items()
                    if job.startswith("grid-") and stats["steady_update_samples"] >= 5]
    if not train_ratios:
        return cells, {}
    train_factor = statistics.median(train_ratios)
    ratios = []
    for job, actual in observed_rates.items():
        if not job.startswith("grid-") or actual["additional_predictions"] < 10000:
            continue
        historic = cells[job]
        midpoint = statistics.mean(float(historic[f"formal_five_once_hour_{side}"])
                                   for side in ("low", "high"))
        actual_hours = 5 * int(historic["formal_assumed_test_users"]) / actual["predictions_per_second"] / 3600
        ratios.append({"job": job, "history_after_training_correction_hours": midpoint * train_factor,
                       "observed_five_condition_equivalent_hours": actual_hours,
                       "ratio": actual_hours / (midpoint * train_factor)})
    if not ratios:
        return cells, {}
    # Keep half the prior weight because only the first co-resident GRID
    # routes have completed or produced substantial full-evaluation output.
    scale = (1 + statistics.median(row["ratio"] for row in ratios)) / 2
    adjusted = {}
    for name, historic in cells.items():
        target = dict(historic)
        if name.startswith("grid-"):
            for side in ("low", "high"):
                evaluation = f"formal_five_once_hour_{side}"
                total = f"formal_wall_hour_{side}"
                hours = float(historic[evaluation])
                target[evaluation] = hours * scale
                target[total] = float(historic[total]) + target[evaluation] - hours
        adjusted[name] = target
    return adjusted, {"central_eval_scale_after_training_correction": scale, "ratios": ratios}


def forecast(evidence, raw, tools, matrix):
    public = sorted((evidence / "live-observations").glob("T*.json"))
    observations = [read(path) for path in public if not path.name.endswith("-artifacts.json")]
    observations.sort(key=lambda value: value["started_capture_at"])
    artifacts = [read(path) for path in public if path.name.endswith("-artifacts.json")]
    artifacts.sort(key=lambda value: value["started_at"])
    latest = observations[-1]
    basis = tools.stamp(latest["started_capture_at"])
    cells = tools.historic(matrix)
    files = [p for p in raw.glob("jobs/**/updates.jsonl") if p.is_file()]
    measured = tools.updates(files, cells, observations)
    queue = latest["queue"]
    state = queue["jobs"]
    live = queue.get("resources", {}).get("workers", {})
    prior = tools.e_prior([], observations)
    e_projection = prior["E_remaining_evaluation"] if prior else None
    until_release = e_projection["remaining_hours"] if e_projection else None
    scenarios = {"two_slots_continuous": (2, None, 0),
                 "four_slots_now_hypothetical": (4, None, 0)}
    if until_release is not None:
        scenarios["after_e_releases_then_three"] = (2, 3, until_release)
        scenarios["after_e_releases_then_four"] = (2, 4, until_release)
    exits = {}
    for name, job in state.items():
        attempts = job["attempts"]
        if job["state"] == "COMPLETE" and attempts and attempts[-1].get("ended_at"):
            exits[name] = tools.stamp(attempts[-1]["ended_at"])
    rates = row_rates(artifacts, exits, tools.stamp)
    central_cells, calibration = calibrated_central(cells, rates, measured)
    return {
        "as_of": basis.isoformat(), "latest_actual_train_speed": measured,
        "actual_native_evaluation_rates_from_snapshot_deltas": rates,
        "GRID_eval_midpoint_calibration": calibration,
        "E_evaluation": prior,
        "GRID": {
            label: {pace: tools.grid_run(central_cells if pace == "central" else cells,
                                         state, live, measured, slots, pace, basis, added, after)
                    for pace in ("fast", "central", "slow")}
            for label, (slots, added, after) in scenarios.items()
        },
        "PU": tools.pu_run(cells[tools.PU], state, measured, prior, basis, None),
        "assumptions": [
            "Four slots from the cutoff is a comparison case. While E holds GPU1, the observed GRID capacity is two.",
            "The E-release cases add one or two GPU1 slots at E's observed native-evaluation projection.",
            "A long PU BF16 phase can temporarily use one of GPU0's GRID slots. The three-slot case "
            "is the main planning case after E if co-residency falls below the current training phase.",
            "GRID train speed uses actual optimizer timings. The midpoint of test duration blends the prior with "
            "substantial actual evaluation-rate samples. The fast/slow bounds keep the historical test range "
            "and no calculation assumes identical throughput across the remaining datasets.",
            "PU train uses actual optimizer durations; future segment/validation overhead is a historical prior. "
            "PU full BF16 test uses observed E same-evaluator throughput as a proxy.",
            "Technical readiness includes the required test outputs. Scientific/manual acceptance is separate.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--matrix", type=Path, default=MATRIX)
    parser.add_argument("--forecast-script", type=Path, default=FORECAST)
    parser.add_argument("--evidence", type=Path, default=SUPPORT / "evidence")
    options = parser.parse_args()
    print(json.dumps(forecast(options.evidence, options.raw, load_forecast(options.forecast_script), options.matrix),
                     indent=2, allow_nan=False))
