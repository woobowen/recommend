"""Cross-check a frozen or point-in-time solo QU capture against an independent calculation."""

import json
import sys
from pathlib import Path


def main():
    folder = Path(sys.argv[1])
    run = folder / "run"
    scenario = "solo-llama-qu"
    worker = run / scenario / "llama-qu-01"
    events = [json.loads(line) for line in (run / "coordinator.jsonl").read_text().splitlines()]
    window, = [event for event in events
               if event["scenario"] == scenario and event["event"] == "measurement_end"]
    lo, hi = window["start_monotonic_ns"], window["end_monotonic_ns"]
    records = [json.loads(line) for line in (worker / "updates.jsonl").read_text().splitlines()]
    exact = [row for row in records if lo <= row["start_monotonic_ns"] < row["end_monotonic_ns"] <= hi]
    assert [row["step"] for row in exact] == [2, 3, 4]
    assert all(row["phase"] == "measure" and row["groups"] == row["windows"] == 4 for row in exact)
    assert len(exact) == window["completed_updates"]["llama-qu-01"]
    durations = sorted((r["end_monotonic_ns"] - r["start_monotonic_ns"]) / 1e9 for r in exact)
    seconds = (hi - lo) / 1e9
    events = [json.loads(line) for line in (run / "resources.jsonl").read_text().splitlines()]
    proc = json.loads((worker / "train-process.json").read_text())
    gpu, pid = proc["cuda_visible_devices"], proc["pid"]
    samples = [e for e in events if e["scenario"] == scenario and lo <= e["monotonic_ns"] <= hi]
    common = [e for e in samples
              if any(a["gpu_uuid"] == gpu and a["pid"] == str(pid) for a in e["apps"])]
    peak = max(int(d["memory.used"]) for e in samples for d in e["devices"] if d["uuid"] == gpu)
    independent = {"pid": pid, "common_seconds": seconds, "steps": [2, 3, 4],
                   "window_count": 12, "windows_per_second": 12 / seconds,
                   "median_sec": durations[1], "step_durations_sec_sorted": durations,
                   "common_gpu_samples_with_worker": len(common), "steady_board_peak_MiB": peak}
    # Compare the independent calculation to the release summary.
    from experiments.ipa_eight.benchmark_summary import summarize

    result = next(scene for scene in summarize(folder)["scenarios"] if scene["id"] == scenario)
    assert result["common_training_criterion_met"]
    assert independent["median_sec"] == result["workers"][0]["median_s"]
    assert independent["windows_per_second"] == result["routes"]["llama"]["windows_per_second"]
    assert independent["steady_board_peak_MiB"] == result["resources"]["steady_board_peak"]["used_MiB"]
    assert independent["common_gpu_samples_with_worker"] == result["resources"]["all_training_pids_common_samples"]
    print(json.dumps({**independent, "matches_summary": True}))


if __name__ == "__main__":
    main()
