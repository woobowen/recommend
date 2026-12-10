"""Independently join raw process, CUDA, timing, source and result identities."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import posixpath
import re
import statistics
import subprocess


def load(path):
    return json.loads(path.read_text()) if path.is_file() else None


def rows(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git_bytes(expr):
    return subprocess.check_output(["git", "show", expr])


def historical_parameters():
    accepted = "0ff61ae0a59d927cb91f4d310eca1cd65c864467"
    folder = "experiments/ipa_eight/"
    catalog = {}
    for path in ("grid_units.json", "llama_unit.json"):
        catalog.update(json.loads(git_bytes(accepted + ":" + folder + path)))
    base = {route: json.loads(git_bytes(accepted + ":experiments/experiment_e/" + route + ".json"))
            for route in ("grid", "llama")}
    fields = ("group", "candidate_chunk", "batch", "shuffle_seed", "optimizer", "lr", "betas",
              "adam_eps", "weight_decay", "grad_clip", "lambda_ntp", "beta", "epsilon",
              "disk_floor_gib")
    result = {}
    for name, row in catalog.items():
        route = row["route"]
        defaults = base[route]
        config = {key: defaults[key] for key in fields}
        assets = row.get("assets")
        if "asset_file" in row:
            path = posixpath.normpath(folder + row["asset_file"])
            assets = json.loads(git_bytes(f"{accepted}:{path}"))
        config.update(unit=name, route=route, assets=assets, seed=row["seed"], candidate_seed=row["seed"],
                      warmup=defaults["formal"]["warmup"], dataset=row["dataset"], framework=row["framework"])
        config.update({key: value for key, value in row.get("settings", {}).items() if key in config})
        result[name] = config
    return result


def elapsed(bounds):
    return (bounds[1] - bounds[0]) / 1e9


def limits(record):
    return record["start_monotonic_ns"], record["end_monotonic_ns"]


def measure(steps, window):
    if window is None:
        return []
    return [r for r in steps if r["phase"] == "measure"
            and window[0] <= r["start_monotonic_ns"] < r["end_monotonic_ns"] <= window[1]]


def values_on_gpu(sample, gpu):
    return {int(p["pid"]): int(p["used_memory"].split()[0]) for p in sample["apps"]
            if p["gpu_uuid"] == gpu and p["used_memory"].split()[0].isdigit()}


def has_all(sample, gpu, pids):
    return bool(pids) and pids <= values_on_gpu(sample, gpu).keys()


def check_capture(root):
    request = load(root / "runner/request.json")
    status = load(root / "runner/status.json")
    cleanup = load(root / "runner/cleanup.json")
    accepted = load(root / "runner/accepted.json")
    runtime = request["capture_version"]
    manifest = load(root / "manifest.json")
    assert manifest["job_id"] == status["job_id"] == request["job_id"]
    assert status["status"] not in {"ACCEPTED", "RUNNING", "CONTROL_LOST"}
    assert status["cleanup"] == cleanup
    assert sha(git_bytes(f"{runtime}:tools/sid-extensions-prep/runner.py")) == accepted["runner_sha256"]
    release = Path(request["cwd"])
    for receipt in request["inputs"]:
        relative = Path(receipt["path"]).relative_to(release).as_posix()
        assert sha(git_bytes(f"{runtime}:{relative}")) == receipt["sha256"], relative
    assert {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == {
        "manifest.json", *manifest["files"]
    }
    for name, identity in manifest["files"].items():
        raw = (root / name).read_bytes()
        assert {"bytes": len(raw), "sha256": sha(raw)} == identity, name
    observation = cleanup["last_observation"]
    clean = cleanup["verified"] and all(not observation[k] for k in (
        "owned_live", "unconfirmed_live", "unsupported_live", "zombies", "scan_errors"))
    summary = {"job": request["job_id"], "commit": runtime, "target_gpu": request["env"]["CUDA_VISIBLE_DEVICES"],
               "git_source_files_checked": len(request["inputs"]), "capture_members_checked": len(manifest["files"]),
               "terminal_status": status["status"], "exit_code": status["exit_code"], "verified_empty": clean,
               "runner_task_signals": len(cleanup["events"])}
    if not clean:
        raise ValueError(f"Terminal cleanup evidence not verified in {root}")
    return request, summary, Path(manifest["run"])


def audit_stage(run, scene_root, events):
    stages = []
    launches = {e["pid"]: e for e in events if e["event"] == "launch"}
    for result in events:
        if result["event"] != "exit":
            continue
        pid = result["pid"]
        launch = launches[pid]
        directory = scene_root.parent / Path(launch["log"]).relative_to(run).parent
        assert result["stage"] == launch["stage"] and result["worker"] == launch["worker"]
        process = load(directory / f"{result['stage']}-process.json")
        if process:
            assert pid == process["pid"] and process["start_ticks"] == launch["identity"]["start_ticks"]
            assert result["returncode"] != 0 or result["marker_present"]
        marker = load(directory / result["marker"])
        assert result["marker_present"] == (marker is not None)
        checkpoint = load(directory / "evaluated_checkpoint.json")
        validation = None
        if result["stage"] == "evaluate" and marker is not None:
            assert checkpoint is not None
            stage_cfg = load(directory / "effective.json")
            if stage_cfg and stage_cfg["route"] == "grid":
                axle = load(directory / "validation_axis.json")
                generated = rows(directory / "evaluation/Normal.jsonl")
                assert axle["native_batch"] == 8 and axle["beam"] == 10
                assert [r["user_id"] for r in generated] == axle["user_ids"]
                assert [len(r["history_items"]) for r in generated] == axle["history_lengths"]
                assert all(len(r["candidate_sid"]) == axle["beam"] for r in generated)
                assert len(generated) == marker["Normal"]["users"] == len(axle["user_ids"])
                local_resume = load(directory / "resume_complete.json")
                if local_resume:
                    assert checkpoint == local_resume["checkpoint"]
                validation = {"users": len(generated), "batch": axle["native_batch"],
                              "beam": axle["beam"], "histories": axle["history_lengths"]}
        if result["stage"] in {"train", "resume"} and marker is not None:
            checkpoint = marker.get("checkpoint")
            if checkpoint:
                metadata = load(directory / f"checkpoint-{checkpoint['step']}.json")
                assert checkpoint == metadata and re.fullmatch(r"[a-f0-9]{64}", checkpoint["sha256"])
                if result["stage"] == "resume":
                    resumed = load(directory / "resumed.json")
                    original = load(directory / "training_complete.json")
                    assert resumed["checkpoint"] == original["checkpoint"]
                    assert resumed["exact_parameter_optimizer_rng_readback"]
                    assert checkpoint["step"] == resumed["checkpoint"]["step"] + 1
        stages.append({"worker": result["worker"], "stage": result["stage"], "pid": pid,
                       "returncode": result["returncode"], "cuda_oom": result["cuda_oom"],
                       "marker_present": result["marker_present"], "checkpoint": checkpoint,
                       "grid_native_validation": validation})
    return stages


def compare(actual, reported, label, discrepancies):
    if isinstance(actual, float) and isinstance(reported, (int, float)):
        equal = math.isclose(actual, reported, rel_tol=1e-12, abs_tol=1e-12)
    else:
        equal = actual == reported
    if not equal:
        discrepancies.append({"at": label, "recomputed": actual, "reported": reported})


def audit_evaluations(scene_root, run, events, samples, gpu, all_roots):
    found = []
    for event in events:
        if event["event"] != "mixed_evaluation":
            continue
        directory = scene_root.parent / Path(event["output"]).relative_to(run)
        peer_root = directory.parent if event["label"] == "direct_after_train_oom" else scene_root
        native = load(directory / "native_validation_window.json")
        evaluation = load(directory / "evaluation.json")
        output = {"label": event["label"], "returncode": event["returncode"],
                  "pid": event["evaluator"], "native_seconds": None}
        found.append(output)
        if not (native and evaluation):
            continue
        assert native["pid"] == event["evaluator"]
        bounds = limits(native)
        assert limits(event)[0] <= native["model_loaded_monotonic_ns"] <= bounds[0] < bounds[1] <= limits(event)[1]
        physical = {native["pid"]}
        overlap = {}
        completion = {}
        for name in event["peer_workers"]:
            p = peer_root / name
            process = load(p / "train-process.json")
            assert process["cuda_index"] == 0 and process["cuda_visible_devices"] == gpu
            physical.add(process["pid"])
            workload = [u for u in rows(p / "updates.jsonl") if u["phase"] == "measure"]
            overlap[name] = [u["step"] for u in workload if max(u["start_monotonic_ns"], bounds[0])
                             < min(u["end_monotonic_ns"], bounds[1])]
            completion[name] = sum(bounds[0] <= u["end_monotonic_ns"] <= bounds[1] for u in workload)
        matching = [s for s in samples if bounds[0] <= s["monotonic_ns"] <= bounds[1] and has_all(s, gpu, physical)]
        axis = load(directory / "validation_axis.json")
        native_cfg = load(directory / "evaluation/effective_eval.json")
        predictions = rows(directory / "evaluation/Normal/predictions.jsonl")
        assert native_cfg["dtype"] == "bfloat16" and native_cfg["num_beams"] == 20
        assert [p["row_idx"] for p in predictions] == axis["row_indices"]
        assert [len(p["history_item_ids"]) for p in predictions] == axis["history_lengths"]
        assert len(predictions) == evaluation["Normal"]["users"] == 4
        assert all(len(p["candidates"]) == 20 for p in predictions)
        receipt = load(directory / "evaluated_checkpoint.json")
        origin = load(directory / "evaluated_checkpoint_origin.json")
        if origin:
            parent_root, parent_path = all_roots[origin["job_id"]]
            bound = parent_root / "run" / Path(origin["source"]).relative_to(parent_path)
            original = (load(bound / "resume_complete.json") or load(bound / "training_complete.json"))["checkpoint"]
            assert receipt == original
            assert load(bound / "identity.json")["source_commit"] == origin["source_commit"]
        output.update(native_seconds=elapsed(bounds), native_all_pids_samples=len(matching),
                      origin=origin, checkpoint=receipt, peer_step_intersections=overlap,
                      peer_completions=completion, native_users=len(predictions),
                      generated_candidates=sum(len(p["candidates"]) for p in predictions),
                      history_lengths=axis["history_lengths"])
    return found


def audit_mixed_resume(root, scene, events, samples, gpu):
    if scene["lifecycle"] != "mixed":
        return None
    llama = next(w["id"] for w in scene["workers"] if w["unit"].startswith("llama"))
    related = [e for e in events if e.get("worker") == llama and e.get("stage") == "resume"]
    if not related:
        return None
    opened = next(e for e in related if e["event"] == "launch")
    ended = next((e for e in related if e["event"] == "exit"), None)
    if ended is None:
        return {"pid": opened["pid"], "observed_exit": False}
    assert opened["pid"] == ended["pid"]
    bounds = opened["started_monotonic_ns"], ended["monotonic_ns"]
    pids = {opened["pid"]}
    input_progress = {}
    for peer in (w["id"] for w in scene["workers"] if w["id"] != llama):
        pids.add(load(root / peer / "train-process.json")["pid"])
        steps = rows(root / peer / "updates.jsonl")
        input_progress[peer] = sum(bounds[0] <= u["end_monotonic_ns"] <= bounds[1] for u in steps)
    same_device = sum(bounds[0] <= s["monotonic_ns"] <= bounds[1] and has_all(s, gpu, pids) for s in samples)
    evaluator = next((e for e in events if e["event"] == "launch" and e.get("stage") == "evaluate"), None)
    delay = (evaluator["started_monotonic_ns"] - bounds[1]) / 1e9 if evaluator else None
    if evaluator:
        assert delay >= 0
    return {"pid": opened["pid"], "observed_exit": True, "returncode": ended["returncode"],
            "peer_updates": input_progress, "all_pids_same_device_samples": same_device,
            "delay_to_independent_evaluator_seconds": delay}


def audit(captures, report):
    attempts = []
    scenes_to_source = {}
    sources = {}
    for root in captures:
        request, outcome, server_root = check_capture(root)
        attempts.append(outcome)
        sources[request["job_id"]] = root, server_root
        events = rows(root / "run/coordinator.jsonl")
        plan = load(root / "run/plan.json")
        assert plan == json.loads(git_bytes(f"{request['capture_version']}:experiments/ipa_eight/benchmark_plan.json"))
        samples = rows(root / "run/resources.jsonl")
        for scene in plan["scenarios"]:
            name = scene["id"]
            scene_events = [e for e in events if e["scenario"] == name]
            if scene_events or name not in scenes_to_source:
                scenes_to_source[name] = (root / "run" / name, server_root, scene, scene_events,
                                          [s for s in samples if s["scenario"] == name], outcome)
    assert len({o["target_gpu"] for o in attempts}) == 1
    gpu = attempts[0]["target_gpu"]
    assert report["gpu"] == gpu
    baseline = {}
    solo_indexes = {}
    defaults = historical_parameters()
    better, normalized_grid = [], []
    output = {"attempts": attempts, "scenarios": [], "discrepancies": []}
    issues = output["discrepancies"]
    for state in report["scenarios"]:
        name = state["id"]
        root, remote, plan, events, samples, origin = scenes_to_source[name]
        assert state["job_id"] == origin["job"]
        found = [limits(e) for e in events if e["event"] == "measurement_end"]
        assert len(found) <= 1
        bounds = next(iter(found), None)
        expected = len(plan["workers"])
        assert state["window"] == (list(bounds) if bounds else None) and state["target"] == expected
        durations, works, normalized, pids = {}, {}, defaultdict(list), set()
        steps_by_worker = {}
        scene_result = {"id": name, "job": origin["job"], "window_ns": bounds, "workers": {},
                        "stages": audit_stage(remote, root, events), "routes": {},
                        "mixed_native": audit_evaluations(root, remote, events, samples, gpu, sources),
                        "mixed_resume": audit_mixed_resume(root, plan, events, samples, gpu)}
        output["scenarios"].append(scene_result)
        for spec, reported in zip(plan["workers"], state["workers"], strict=True):
            worker = spec["id"]
            assert worker == reported["id"]
            path = root / worker
            method = spec["unit"], spec["method"]
            proc = load(path / "train-process.json")
            config = load(path / "effective.json")
            evidence = load(path / "identity.json")
            if proc:
                assert proc["cuda_index"] == 0 and proc["cuda_visible_devices"] == gpu
                assert proc["source_commit"] == origin["commit"] and proc["job_id"] == origin["job"]
                pids.add(proc["pid"])
            raw_updates = rows(path / "updates.jsonl")
            if config and evidence:
                schedules = evidence["inputs"]["indices"]
                assert config["training_condition"] == "Normal" and config["evaluation_conditions"] == ["Normal"]
                for key, value in defaults[spec["unit"]].items():
                    assert config[key] == value, (name, worker, key)
                if name.startswith("solo-"):
                    solo_indexes[method] = schedules
                if method in solo_indexes:
                    reference = solo_indexes[method]
                    assert schedules[:len(reference)] == reference
                for sequence, update in enumerate(raw_updates, 1):
                    assert update["step"] == sequence and update["training_row_indices"] == schedules[sequence - 1]
                    assert update["windows"] == update["groups"] == config["batch"]
                    assert config["group"] == update["candidates_per_group"]
                    assert update["candidate_chunk"] == config["candidate_chunk"]
                    assert math.isclose(update["lr"], config["lr"] * min(1, sequence / config["warmup"]))
                    assert all(math.isfinite(update[k]) for k in (
                        "actor", "forward_kl", "gold_ntp", "total_loss", "gradient_norm_preclip"))
            timed = measure(raw_updates, bounds)
            steps_by_worker[worker] = timed
            times = {u["step"]: elapsed(limits(u)) for u in timed}
            middle = statistics.median(times.values()) if times else None
            previous = baseline.get(method)
            slow = middle / previous["median"] if middle is not None and previous else None
            same_steps = sorted(times.keys() & previous["times"].keys()) if previous else []
            same_slow = (statistics.median(times[i] / previous["times"][i] for i in same_steps) if same_steps else None)
            work = sum(u["windows"] for u in timed)
            durations[worker], works[worker] = middle, work
            route = reported["route"]
            if timed and previous:
                normalized[route].append(previous["median"] * len(timed))
            for key, value in {"common_updates": len(times), "common_windows": work, "median_s": middle,
                               "slowdown": slow,
                               "steady_torch_peak_allocated_B": max((u["cuda_peak_allocated_B"] for u in timed),
                                                                   default=None),
                               "steady_torch_peak_reserved_B": max((u["cuda_peak_reserved_B"] for u in timed),
                                                                  default=None)}.items():
                compare(value, reported[key], f"{name}/{worker}/{key}", issues)
            if "matching_solo_step_ids" in reported:
                compare(same_steps, reported["matching_solo_step_ids"], f"{name}/{worker}/paired_steps", issues)
                compare(same_slow, reported["matching_solo_median_slowdown"], f"{name}/{worker}/paired_slowdown", issues)
            scene_result["workers"][worker] = {"pid": proc["pid"] if proc else None, "updates": len(times),
                                                "windows": work, "median_seconds": middle,
                                                "slowdown": slow, "matching_solo_step_ids": same_steps,
                                                "matching_solo_median_slowdown": same_slow}
            if name.startswith("solo-") and times:
                native = load(path / "native_validation_window.json")
                baseline[method] = {"median": middle, "times": times, "native": elapsed(limits(native)) if native else None}
        chosen = [s for s in samples if bounds and bounds[0] <= s["monotonic_ns"] <= bounds[1]]
        for s in samples:
            assert all(not (int(p["pid"]) in pids and p["gpu_uuid"] != gpu) for p in s["apps"])
        coactive = sum(has_all(s, gpu, pids) for s in chosen) if len(pids) == expected else 0
        scene_result["all_target_training_pids_in_common_samples"] = coactive
        if coactive != state["resources"]["all_training_pids_common_samples"]:
            compare(coactive, state["resources"]["all_training_pids_common_samples"],
                    name + "/simultaneous_gpu", issues)
        peak = lambda sliced: max((int(d["memory.used"]) for s in sliced for d in s["devices"]
                                   if d["uuid"] == gpu), default=None)
        rss = max((sum(p.get("VmRSS", 0) for p in s["active"]) for s in samples), default=None)
        ram = min((int(s["host_memory"]["MemAvailable"].split()[0]) for s in samples), default=None)
        scene_result.update(peak_board_mib=peak(samples), peak_steady_board_mib=peak(chosen),
                            peak_direct_rss_kib=rss, min_host_available_ram_kib=ram)
        for label, value in [("board_peak", peak(samples)), ("steady_board_peak", peak(chosen))]:
            target = state["resources"][label]
            compare(value, target["used_MiB"] if target else None, f"{name}/{label}", issues)
        compare(rss, state["resources"]["aggregate_rss_peak_KiB"], name + "/peak_rss", issues)
        compare(ram, state["resources"]["min_available_ram_KiB"], name + "/min_ram", issues)
        if bounds:
            wall = elapsed(bounds)
            compare(wall, state["window_s"], name + "/wall_s", issues)
            if state["common_training_criterion_met"] and (not coactive or not all(works.values())):
                issues.append({"at": name, "problem": "claimed success without sampled simultaneous progress"})
            for route, metrics in state["routes"].items():
                selected = [r["id"] for r in state["workers"] if r["route"] == route]
                work = sum(works[w] for w in selected)
                serial = sum(normalized[route]) if len(normalized[route]) == len(selected) else None
                compare(work / wall, metrics["windows_per_second"], f"{name}/{route}/throughput", issues)
                compare(serial, metrics["estimated_serial_seconds_for_same_work"], f"{name}/{route}/serial", issues)
                speedup = serial / wall if serial else None
                compare(speedup, metrics["same_work_speedup"], f"{name}/{route}/speedup", issues)
                result = {"windows": work, "windows_per_second": work / wall, "solo_equivalent_seconds": serial,
                          "same_work_speedup": speedup}
                scene_result["routes"][route] = result
                if name.startswith("grid-") and state["common_training_criterion_met"]:
                    better.append((result["windows_per_second"], name))
                    if speedup:
                        normalized_grid.append((speedup, name))
            if plan["lifecycle"] == "mixed":
                ll = next(w["id"] for w in plan["workers"] if w["unit"].startswith("llama"))
                scene_result["grid_progress_each_full_llama_step"] = [
                    {"llama_step": update["step"],
                     "grid_updates": {worker: len(measure(peer, limits(update)))
                                      for worker, peer in steps_by_worker.items() if worker != ll}}
                    for update in steps_by_worker[ll]
                ]
                compare(scene_result["grid_progress_each_full_llama_step"],
                        [{"llama_step": r["llama_step"], "grid_updates": r["grid_updates"]}
                         for r in state["mixed_per_llama_step"]], name + "/per_llama_step", issues)
        for raw, calculated in zip(scene_result["mixed_native"], state["mixed_evaluation_evidence"], strict=True):
            assert raw["label"] == calculated["label"]
            ll = next(w for w in plan["workers"] if w["unit"].startswith("llama"))
            solo = baseline.get((ll["unit"], ll["method"]), {}).get("native")
            if raw["native_seconds"] and solo:
                raw["slowdown"] = raw["native_seconds"] / solo
            for a, b in [("native_all_pids_samples", "all_eval_and_peer_pids_in_native_samples"),
                         ("peer_step_intersections", "native_step_intersections"), ("slowdown", "native_slowdown")]:
                compare(raw.get(a, {} if a == "peer_step_intersections" else 0 if a.endswith("samples") else None),
                        calculated.get(b), f"{name}/{raw['label']}/{a}", issues)
    output["best_observed_grid_throughput"] = max(better) if better else None
    output["best_observed_work_normalized_grid_speedup"] = max(normalized_grid) if normalized_grid else None
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, nargs="+")
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    result = audit(args.capture, load(args.summary))
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if result["discrepancies"] else 0)
