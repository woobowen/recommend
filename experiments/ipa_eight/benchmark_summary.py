"""Recompute same-card throughput from captured optimizer intervals."""

import argparse
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def inside(row, window):
    return (row["phase"] == "measure" and window is not None and
            window[0] <= row["start_monotonic_ns"] < row["end_monotonic_ns"] <= window[1])


def quantile(values, fraction):
    if not values:
        return None
    data = sorted(values)
    index = (len(data) - 1) * fraction
    low = int(index)
    return data[low] + (index - low) * (data[min(low + 1, len(data) - 1)] - data[low])


def stage_totals(rows):
    result = {}
    for key in sorted({r["stage"] for r in rows}):
        stage = [r for r in rows if r["stage"] == key]
        result[key] = {
            "records": len(stage), "ok": sum(r["ok"] for r in stage),
            "wall_s": sum(r["wall_sec"] for r in stage),
            "peak_allocated_B": max(r["peak_allocated_B"] for r in stage),
            "peak_reserved_B": max(r["peak_reserved_B"] for r in stage),
        }
    return result


def worker(root, spec, window, baselines):
    path = root / spec["id"]
    rows = lines(path / "updates.jsonl")
    proc = read(path / "train-process.json") or {}
    measured = [row for row in rows if inside(row, window)]
    if any(r["step"] != i or r["windows"] != r["groups"] for i, r in enumerate(rows, 1)):
        raise ValueError(f"Invalid optimizer sequence in {path}")
    duration = [(r["end_monotonic_ns"] - r["start_monotonic_ns"]) / 1e9 for r in measured]
    mid = median(duration) if duration else None
    solo = baselines.get((spec["unit"], spec["method"]))
    return {
        "id": spec["id"], "unit": spec["unit"], "method": spec["method"],
        "route": "llama" if spec["unit"].startswith("llama") else "grid",
        "pid": proc.get("pid"), "cuda_visible_devices": proc.get("cuda_visible_devices"),
        "cuda_index": proc.get("cuda_index"),
        "updates": {phase: sum(r["phase"] == phase for r in rows)
                    for phase in ("warmup", "measure", "resume")},
        "common_updates": len(measured), "common_windows": sum(r["windows"] for r in measured),
        "common_steps": [r["step"] for r in measured],
        "common_step_durations_s": duration,
        "median_s": mid, "solo_median_s": solo, "slowdown": mid / solo if mid and solo else None,
        "p10_s": quantile(duration, .1), "p90_s": quantile(duration, .9),
        "torch_peak_allocated_B": max((r["cuda_peak_allocated_B"] for r in rows), default=None),
        "torch_peak_reserved_B": max((r["cuda_peak_reserved_B"] for r in rows), default=None),
        "steady_torch_peak_allocated_B": max((r["cuda_peak_allocated_B"] for r in measured), default=None),
        "steady_torch_peak_reserved_B": max((r["cuda_peak_reserved_B"] for r in measured), default=None),
        "train": read(path / "training_complete.json"), "resume": read(path / "resume_complete.json"),
        "validation_axis": read(path / "validation_axis.json"),
        "evaluation": read(path / "evaluation.json"),
        "native_evaluation_window": read(path / "native_validation_window.json"),
        "stages": stage_totals(lines(path / "stages.jsonl")),
    }


def amount(value):
    parts = str(value).split()
    return int(parts[0]) if parts and parts[0].isdigit() else None


def resource_summary(samples, gpu, pids, window):
    peaks, host = [], []
    observed, other = set(), set()
    pid_peaks = {}
    common_pid_counts = []
    for sample in samples:
        stamp = sample["monotonic_ns"]
        present = set()
        for device in sample["devices"]:
            used = amount(device["memory.used"])
            if device["uuid"] == gpu and used is not None:
                peaks.append({"used_MiB": used, "stamp": stamp, "active": sample["active"],
                              "reserved_MiB": amount(device["memory.reserved"])})
        for app in sample["apps"]:
            pid, used = int(app["pid"]), amount(app["used_memory"])
            if app["gpu_uuid"] != gpu:
                if pid in pids:
                    other.add(pid)
                continue
            if used is not None:
                pid_peaks[pid] = max(used, pid_peaks.get(pid, 0))
            if pid in pids:
                present.add(pid)
        if window and window[0] <= stamp <= window[1]:
            observed.update(present)
            common_pid_counts.append(len(present))
        host.append({
            "ram": amount(sample["host_memory"]["MemAvailable"]),
            "swap": amount(sample["host_memory"]["SwapFree"]),
            "rss": sum(p.get("VmRSS", 0) for p in sample["active"]),
            "threads": sum(p.get("Threads", 0) for p in sample["active"]),
            "cpu": sample.get("cpu_busy_fraction"), "disk": sample["output_disk_free_bytes"],
        })
    steady = [p for p in peaks if window and window[0] <= p["stamp"] <= window[1]]
    return {
        "samples": len(samples), "per_pid_peak_MiB": pid_peaks, "target_pids": sorted(observed),
        "peak_training_pids_in_one_common_sample": max(common_pid_counts, default=0),
        "all_training_pids_common_samples": sum(n == len(pids) for n in common_pid_counts) if pids else 0,
        "training_pids_on_other_gpus": sorted(other),
        "board_peak": max(peaks, key=lambda p: p["used_MiB"], default=None),
        "steady_board_peak": max(steady, key=lambda p: p["used_MiB"], default=None),
        "min_available_ram_KiB": min((h["ram"] for h in host), default=None),
        "min_free_swap_KiB": min((h["swap"] for h in host), default=None),
        "aggregate_rss_peak_KiB": max((h["rss"] for h in host), default=None),
        "aggregate_thread_peak": max((h["threads"] for h in host), default=None),
        "max_host_busy_cpu_fraction": max((h["cpu"] for h in host if h["cpu"] is not None), default=None),
        "min_output_disk_B": min((h["disk"] for h in host), default=None),
        "initial_vmstat": samples[0]["vmstat"] if samples else None,
        "terminal_vmstat": samples[-1]["vmstat"] if samples else None,
    }


def route_totals(workers, seconds):
    windows = sum(w["common_windows"] for w in workers)
    serial = (sum(w["common_updates"] * w["solo_median_s"] for w in workers)
              if workers and all(w["common_updates"] and w["solo_median_s"] for w in workers) else None)
    return {
        "windows": windows, "windows_per_second": windows / seconds if seconds else None,
        "estimated_serial_seconds_for_same_work": serial,
        "same_work_speedup": serial / seconds if serial and seconds else None,
    }


def mixed_steps(root, workers, window):
    llama = next(w for w in workers if w["route"] == "llama")
    peers = {w["id"]: lines(root / w["id"] / "updates.jsonl")
             for w in workers if w["route"] == "grid"}
    result = []
    for row in lines(root / llama["id"] / "updates.jsonl"):
        if inside(row, window):
            interval = [row["start_monotonic_ns"], row["end_monotonic_ns"]]
            result.append({"llama_step": row["step"], "interval": interval,
                           "grid_updates": {key: sum(inside(step, interval) for step in steps)
                                            for key, steps in peers.items()}})
    return result


def mixed_evaluations(root, events, samples, gpu):
    results = []
    for event in events:
        if event["event"] != "mixed_evaluation":
            continue
        parent = root / "evaluation-after-train-oom" if event["label"] == "direct_after_train_oom" else root
        output = parent / Path(event["output"]).name
        native = event.get("native_window")
        overlaps = {}
        peer_pids = []
        if native:
            begin, end = native["start_monotonic_ns"], native["end_monotonic_ns"]
            for peer in event["peer_workers"]:
                path = parent / peer
                overlaps[peer] = [r["step"] for r in lines(path / "updates.jsonl")
                                  if r["phase"] == "measure" and
                                  max(r["start_monotonic_ns"], begin) < min(r["end_monotonic_ns"], end)]
                proc = read(path / "train-process.json")
                if proc:
                    peer_pids.append(proc["pid"])
        expected = {*peer_pids, event["evaluator"]}
        simultaneous = sum(
            expected <= {int(a["pid"]) for a in s["apps"] if a["gpu_uuid"] == gpu}
            for s in samples
            if native and native["start_monotonic_ns"] <= s["monotonic_ns"] <= native["end_monotonic_ns"]
        )
        results.append({
            **event, "native_step_intersections": overlaps,
            "all_eval_and_peer_pids_in_native_samples": simultaneous if len(peer_pids) == 2 else 0,
            "metrics": read(output / "evaluation.json"),
            "validation_axis": read(output / "validation_axis.json"),
            "native_seconds": (native["end_monotonic_ns"] - native["start_monotonic_ns"]) / 1e9
            if native else None,
            "evaluator_process_seconds": (
                (event["end_monotonic_ns"] - event["start_monotonic_ns"]) / 1e9
                if "start_monotonic_ns" in event and "end_monotonic_ns" in event else None),
        })
    return results


def scenario_summary(run, scene, events, samples, gpu, baselines):
    root = run / scene["id"]
    complete = [e for e in events if e["event"] == "measurement_end" and e["kind"] in
                {"anchor_training", "mixed_training", "grid_training"}]
    if len(complete) > 1:
        raise ValueError(f"Duplicate primary windows in {root}")
    window = ([complete[0]["start_monotonic_ns"], complete[0]["end_monotonic_ns"]]
              if complete else None)
    seconds = (window[1] - window[0]) / 1e9 if window else None
    workers = [worker(root, spec, window, baselines) for spec in scene["workers"]]
    if complete and {w["id"]: w["common_updates"] for w in workers} != complete[0]["completed_updates"]:
        raise ValueError(f"Coordinator counts differ from raw optimizer steps in {root}")
    pids = {w["pid"] for w in workers if w["pid"] is not None}
    res = resource_summary(samples, gpu, pids, window)
    observed = set(res["target_pids"])
    advancing = sum(w["common_updates"] > 0 and w["pid"] in observed for w in workers)
    ended = next((e for e in events if e["event"] == "scenario_result"), None)
    started = next((e for e in events if e["event"] == "scenario_start"), None)
    mixed = scene["lifecycle"] == "mixed"
    meets = (
        seconds is not None and seconds >= scene["min_measure_seconds"]
        and advancing == len(workers) and not res["training_pids_on_other_gpus"]
        and res["peak_training_pids_in_one_common_sample"] == len(workers)
        and all(w["cuda_visible_devices"] == gpu and w["cuda_index"] == 0 and
                w["common_updates"] >= (1 if mixed and w["route"] == "grid"
                                        else scene["min_measure_updates"]) for w in workers)
    )
    routes = {}
    for route in ("grid", "llama"):
        subset = [w for w in workers if w["route"] == route]
        if subset:
            routes[route] = route_totals(subset, seconds)
    serial = [route["estimated_serial_seconds_for_same_work"] for route in routes.values()]
    equivalent = sum(serial) if serial and all(s is not None for s in serial) else None
    return {
        "id": scene["id"], "target": len(workers), "joint_training_workers_observed": advancing,
        "common_training_criterion_met": meets, "window": window, "window_s": seconds,
        "total_s": (ended["monotonic_ns"] - started["monotonic_ns"]) / 1e9
        if started and ended else None,
        "routes": routes, "workers": workers, "resources": res, "terminal": ended,
        "mixed_solo_equivalent_seconds": equivalent if mixed else None,
        "mixed_solo_equivalent_speedup": equivalent / seconds if mixed and equivalent and seconds else None,
        "mixed_per_llama_step": mixed_steps(root, workers, window) if mixed else [],
        "mixed_evaluation_evidence": mixed_evaluations(root, events, samples, gpu) if mixed else [],
        "coordinator_events": events,
    }


def summarize(capture, baselines=None):
    run = capture / "run"
    request = read(capture / "runner" / "request.json")
    gpu = request["env"]["CUDA_VISIBLE_DEVICES"]
    plan = read(run / "plan.json")
    events, samples = lines(run / "coordinator.jsonl"), lines(run / "resources.jsonl")
    if baselines is None:
        baselines = {}
    results = []
    for scene in plan["scenarios"]:
        name = scene["id"]
        result = scenario_summary(run, scene, [e for e in events if e.get("scenario") == name],
                                  [s for s in samples if s.get("scenario") == name], gpu, baselines)
        result.update(job_id=request["job_id"], source_commit=request["capture_version"])
        results.append(result)
        if scene["lifecycle"] == "anchor" and result["common_training_criterion_met"]:
            solo = result["workers"][0]
            baselines[(solo["unit"], solo["method"])] = solo["median_s"]
    return {
        "job_id": request["job_id"], "source_commit": request["capture_version"], "gpu": gpu,
        "runner": read(capture / "runner" / "status.json"),
        "cleanup": read(capture / "runner" / "cleanup.json"), "scenarios": results,
    }


def combine(captures):
    baselines, views = {}, []
    latest = {}
    names = []
    for capture in captures:
        view = summarize(capture, baselines)
        if views and view["gpu"] != views[0]["gpu"]:
            raise ValueError("Captures were measured on different physical GPUs")
        for scene in view["scenarios"]:
            if scene["id"] not in names:
                names.append(scene["id"])
            if scene["coordinator_events"] or scene["id"] not in latest:
                latest[scene["id"]] = scene
        views.append({k: value for k, value in view.items() if k != "scenarios"})
    ordered = [latest[name] for name in names]
    baseline_evaluations = {}
    baseline_steps = {}
    for result in ordered:
        for worker_result in result["workers"]:
            key = worker_result["unit"], worker_result["method"]
            times_by_step = dict(zip(worker_result["common_steps"], worker_result["common_step_durations_s"]))
            if result["id"].startswith("solo-") and result["common_training_criterion_met"]:
                baseline_steps[key] = times_by_step
            elif times_by_step and key in baseline_steps:
                shared = set(times_by_step) & baseline_steps[key].keys()
                worker_result["matching_solo_step_ids"] = sorted(shared)
                worker_result["matching_solo_median_slowdown"] = (
                    median(times_by_step[i] / baseline_steps[key][i] for i in shared) if shared else None)
        if result["id"].startswith("solo-llama-"):
            solo = result["workers"][0]
            clocks = solo["native_evaluation_window"]
            if clocks and solo["evaluation"]:
                baseline_evaluations[solo["method"]] = (
                    clocks["end_monotonic_ns"] - clocks["start_monotonic_ns"]) / 1e9
        if result["mixed_evaluation_evidence"]:
            method = next(w["method"] for w in result["workers"] if w["route"] == "llama")
            solo = baseline_evaluations.get(method)
            for item in result["mixed_evaluation_evidence"]:
                item["solo_native_seconds"] = solo
                item["native_slowdown"] = item["native_seconds"] / solo if solo and item["native_seconds"] else None
    return {"gpu": views[0]["gpu"], "runs_in_evaluation_order": views, "scenarios": ordered}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, nargs="+")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = summarize(args.capture[0]) if len(args.capture) == 1 else combine(args.capture)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                      allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
