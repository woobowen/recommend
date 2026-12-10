"""Read-only recomputation of the completed Beam scenario while the sweep runs."""
import json
from pathlib import Path
import statistics


root = Path("/data/bwwu/ipa-eight-20261209/benchmarks/ipa-eight-bench-20261209-r1")
gpu = "GPU-dfff0e95-1db6-e2f4-3431-55bb852fa0ae"
scene = "mixed-llama-beam"
case = root / scene
workers = ("llama-beam-01", "beauty-dec-beam-01", "toys-causal-pu-01")


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")]


def read(path):
    return json.loads(path.read_bytes())


def time_of(record):
    return record["start_monotonic_ns"], record["end_monotonic_ns"]


events = [e for e in jsonl(root / "coordinator.jsonl") if e["scenario"] == scene]
(terminal,) = [e for e in events if e["event"] == "scenario_result"]
assert terminal["outcome"] == "completed" and not terminal["failed_stages"]
(steady,) = [time_of(e) for e in events if e["event"] == "measurement_end"]
(native,) = [e for e in events if e["event"] == "mixed_evaluation"]
begin, end = time_of(native["native_window"])
assert native["returncode"] == 0 and native["native_window"]["pid"] == native["evaluator"]
train_pids = {w: read(case / w / "train-process.json")["pid"] for w in workers}
train, eval_set = set(train_pids.values()), {train_pids[w] for w in workers[1:]} | {native["evaluator"]}
samples = [(s["monotonic_ns"], {int(p["pid"]) for p in s["apps"] if p["gpu_uuid"] == gpu},
            int(next(d["memory.used"] for d in s["devices"] if d["uuid"] == gpu)))
           for s in jsonl(root / "resources.jsonl") if s["scenario"] == scene]
steady_simultaneous = sum(steady[0] <= t <= steady[1] and train <= pids for t, pids, _ in samples)
native_simultaneous = sum(begin <= t <= end and eval_set <= pids for t, pids, _ in samples)
assert steady_simultaneous and native_simultaneous
measured = {}
for worker in workers:
    updates = [u for u in jsonl(case / worker / "updates.jsonl") if u["phase"] == "measure"]
    full = [u for u in updates if steady[0] <= u["start_monotonic_ns"] < u["end_monotonic_ns"] <= steady[1]]
    measured[worker] = dict(updates=len(full), windows=sum(u["windows"] for u in full),
                            median_s=statistics.median((time_of(u)[1] - time_of(u)[0]) / 1e9 for u in full))
    if worker != workers[0]:
        measured[worker]["updates_overlapping_native"] = [u["step"] for u in updates
                                                         if max(begin, time_of(u)[0]) < min(end, time_of(u)[1])]
        measured[worker]["updates_completed_during_native"] = sum(begin <= time_of(u)[1] <= end for u in updates)
        assert measured[worker]["updates_completed_during_native"] >= 1

llama = case / workers[0]
eval_path = case / "direct-evaluation"
trained = read(llama / "training_complete.json")
restored = read(llama / "resumed.json")
resumed = read(llama / "resume_complete.json")
assert restored["checkpoint"] == trained["checkpoint"] and restored["exact_parameter_optimizer_rng_readback"]
assert read(eval_path / "evaluated_checkpoint.json") == resumed["checkpoint"]
assert resumed["updates"] == trained["updates"] + 1
scope = read(eval_path / "evaluation/effective_eval.json")
assert scope["dtype"] == "bfloat16" and scope["num_beams"] == 20
axis = read(eval_path / "validation_axis.json")
print(json.dumps({"scope": "complete Beam scenario, sweep still active", "job": root.name,
                  "commit": read(llama / "identity.json")["source_commit"], "gpu": gpu,
                  "training_simultaneous_pid_samples": steady_simultaneous,
                  "evaluation_simultaneous_pid_samples": native_simultaneous,
                  "training_window_s": (steady[1] - steady[0]) / 1e9, "eval_native_s": (end - begin) / 1e9,
                  "all_phase_board_peak_mib": max(v for _,_,v in samples), "train_pids": train_pids,
                  "measured": measured, "axis": axis, "exit_codes": [e["returncode"] for e in events if e["event"]=="exit"],
                  "restored_step": restored["checkpoint"]["step"], "evaluated_step": resumed["updates"]}, indent=2))
