"""Independently exercise benchmark summary with known, synthetic boundaries."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.ipa_eight.benchmark_summary import summarize


NS = 1_000_000_000
GPU = "GPU-1"
OTHER_GPU = "GPU-2"


def dump(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record) + "\n")


def log(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record) + "\n")


def unit(worker, name):
    return {"id": worker, "unit": name, "method": "PU"}


def provision(run, name, lifecycle, window, workers, moved_pid=None):
    # A worker tuple records ID, unit, PID, B, (start, end) for each step,
    # and the number of post-warmup updates entirely contained in the window.
    scene = {"id": name, "lifecycle": lifecycle, "min_measure_updates": 2,
             "min_measure_seconds": 0, "workers": [unit(w, axis) for w, axis, *_ in workers]}
    scene_dir = run / name
    scene_dir.mkdir()
    counts = {}
    for worker, _, pid, windows, steps, common_count in workers:
        out = scene_dir / worker
        dump(out / "train-process.json", {"pid": pid, "cuda_visible_devices": GPU, "cuda_index": 0})
        counts[worker] = common_count
        for step, (start, end) in enumerate(steps, 1):
            log(out / "updates.jsonl", {
                "phase": "warmup" if step == 1 else "measure", "step": step,
                "windows": windows, "groups": windows, "cuda_peak_allocated_B": 456,
                "cuda_peak_reserved_B": 678, "start_monotonic_ns": start * NS, "end_monotonic_ns": end * NS,
                "wall_sec": end - start,
            })
    begin, end = (value * NS for value in window)
    event_log = run / "coordinator.jsonl"
    kind = {"anchor": "anchor_training", "mixed": "mixed_training", "grid": "grid_training"}[lifecycle]
    log(event_log, {"scenario": name, "event": "scenario_start", "monotonic_ns": begin - NS})
    log(event_log, {"scenario": name, "event": "measurement_end", "kind": kind,
                    "start_monotonic_ns": begin, "end_monotonic_ns": end, "completed_updates": counts})
    log(event_log, {"scenario": name, "event": "scenario_result", "outcome": "completed",
                    "monotonic_ns": end + NS})
    for stamp in (begin, end):
        log(run / "resources.jsonl", {
            "scenario": name, "monotonic_ns": stamp,
            "devices": [{"uuid": GPU, "memory.used": str(200 if stamp == begin else 500),
                         "memory.reserved": "35"}],
            "apps": [{"gpu_uuid": OTHER_GPU if pid == moved_pid else GPU, "pid": str(pid), "used_memory": "100"}
                     for _, _, pid, *_ in workers],
            "active": [{"pid": pid, "VmRSS": 20, "Threads": 2} for _, _, pid, *_ in workers],
            "gpu_uuid": GPU, "host_memory": {"MemAvailable": "2000 kB", "SwapFree": "3000 kB"},
            "output_disk_free_bytes": 1024**3, "vmstat": {},
        })
    return scene


def main():
    with TemporaryDirectory() as temporary:
        capture = Path(temporary)
        run = capture / "run"
        run.mkdir()
        dump(capture / "runner" / "request.json", {"env": {"CUDA_VISIBLE_DEVICES": GPU},
                                                  "job_id": "CPU-fixture", "capture_version": "fixture"})
        solo_l = provision(run, "solo-l", "anchor", (4, 14), [
            ("llama", "llama-asset", 10, 4, [(0, 3), (4, 8), (8, 14)], 2),
        ])
        solo_g = provision(run, "solo-g", "anchor", (22, 26), [
            ("grid", "grid-asset", 20, 16, [(20, 21), (22, 23), (24, 26)], 2),
        ])
        mix = [
            ("llama", "llama-asset", 30, 4, [(96, 99), (100, 107), (107, 118)], 2),
            ("grid-a", "grid-asset", 31, 16, [(94, 96), (98, 100), (100, 103), (105, 108),
                                             (110, 114), (118, 122), (123, 126)], 3),
            ("grid-b", "grid-asset", 32, 16, [(94, 96), (101, 104), (104, 107), (109, 114),
                                             (114, 117), (118, 120), (120, 124)], 5),
        ]
        joint = provision(run, "mixed", "mixed", (100, 120), mix)
        other = provision(run, "other-card", "mixed", (100, 120), mix, moved_pid=32)
        evaluation = run / "mixed" / "direct-evaluation"
        dump(evaluation / "evaluation.json", {"Normal": {"users": 4}})
        dump(evaluation / "validation_axis.json", {"history_lengths": [17, 4, 18, 5]})
        log(run / "coordinator.jsonl", {
            "scenario": "mixed", "event": "mixed_evaluation", "label": "direct",
            "evaluator": 40, "output": str(evaluation), "peer_workers": ["grid-a", "grid-b"],
            "native_window": {"start_monotonic_ns": 121 * NS, "end_monotonic_ns": 123 * NS},
        })
        log(run / "resources.jsonl", {
            "scenario": "mixed", "monotonic_ns": 122 * NS,
            "devices": [{"uuid": GPU, "memory.used": "490", "memory.reserved": "35"}],
            "apps": [{"gpu_uuid": GPU, "pid": str(pid), "used_memory": "100"} for pid in [31, 32, 40]],
            "active": [], "gpu_uuid": GPU, "host_memory": {"MemAvailable": "2000 kB", "SwapFree": "3000 kB"},
            "output_disk_free_bytes": 1024**3, "vmstat": {},
        })
        dump(run / "plan.json", {"scenarios": [solo_l, solo_g, joint, other]})
        result = {row["id"]: row for row in summarize(capture)["scenarios"]}
        assert result["solo-l"]["workers"][0]["median_s"] == 5
        assert result["solo-g"]["workers"][0]["median_s"] == 1.5
        measured = result["mixed"]
        assert measured["common_training_criterion_met"] and measured["joint_training_workers_observed"] == 3
        assert measured["routes"]["grid"]["windows"] == 128
        assert measured["routes"]["grid"]["windows_per_second"] == 6.4
        assert measured["routes"]["grid"]["estimated_serial_seconds_for_same_work"] == 12
        assert measured["routes"]["llama"]["windows_per_second"] == .4
        assert [row["grid_updates"] for row in measured["mixed_per_llama_step"]] == [
            {"grid-a": 1, "grid-b": 2}, {"grid-a": 1, "grid-b": 2},
        ]
        assert measured["resources"]["board_peak"]["used_MiB"] == 500
        assert measured["resources"]["peak_training_pids_in_one_common_sample"] == 3
        assert measured["resources"]["all_training_pids_common_samples"] == 2
        native, = measured["mixed_evaluation_evidence"]
        assert native["native_step_intersections"] == {"grid-a": [6], "grid-b": [7]}
        assert native["all_eval_and_peer_pids_in_native_samples"] == 1
        assert native["metrics"]["Normal"]["users"] == 4
        assert not result["other-card"]["common_training_criterion_met"]
        assert result["other-card"]["resources"]["training_pids_on_other_gpus"] == [32]

        events = run / "coordinator.jsonl"
        before = events.read_text()
        rows = [json.loads(line) for line in before.splitlines()]
        next(r for r in rows if r["scenario"] == "mixed" and r["event"] == "measurement_end")[
            "completed_updates"]["grid-a"] += 1
        events.write_text("".join(json.dumps(row) + "\n" for row in rows))
        try:
            summarize(capture)
        except ValueError as error:
            assert "Coordinator counts differ" in str(error)
        else:
            raise AssertionError("incorrect primary-window update count was accepted")

        print(json.dumps({
            "scope": "synthetic nanosecond transitions with independently calculated results",
            "solo_median_seconds": [5, 1.5], "joint_grid_windows": 128, "joint_grid_windows_per_second": 6.4,
            "joint_grid_estimated_serial_seconds": 12, "joint_llama_windows_per_second": .4,
            "llama_step_grid_updates": [{"grid-a": 1, "grid-b": 2}] * 2,
            "board_peak_MiB": 500, "all_training_pids_common_samples": 2,
            "native_step_intersections": {"grid-a": [6], "grid-b": [7]},
            "all_eval_and_peer_pids_in_native_samples": 1,
            "wrong_gpu_rejected": True, "incorrect_window_counts_rejected": True,
        }))


if __name__ == "__main__":
    main()
