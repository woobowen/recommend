"""Check terminal binding and all reported effect formulas on published receipt bytes."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("support", type=Path)
parser.add_argument("b_archive", type=Path)
parser.add_argument("a_metrics", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
root = args.support / "postformal-core"


def read(path):
    return json.loads((root / path).read_bytes())


def sha(path):
    with (root / path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    with (root / path).open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
        return records, tuple(records[0])


def close(actual, expected):
    assert math.isclose(actual, expected, abs_tol=5e-14, rel_tol=5e-14), (actual, expected)


status = read(args.support / "terminal-verification-20261201.json")
first = read(args.support / "formal-reconnect-r1.json")
runner = status["runner"]
assert runner["status"] == "SUCCEEDED" and runner["exit_code"] == 0 and runner["cleanup_verified"]
assert runner["request_sha256"] == first["runner"]["request_sha256"]
assert runner["job_id"] == first["runner"]["job_id"]
assert not any(runner[key] for key in ("worker_alive", "supervisor_alive", "workgroup_live"))
assert status["completed_output_rehashed"] and status["stage"]["phase"] == "complete"
marker = read("complete.json")
assert marker == status["completed_output"]
assert marker["plan_sha256"] == status["plan_sha256"] and marker["job_id"] == runner["job_id"]
for record, path in (
    ("training_sha256", "training-result.json"), ("training_alignment_sha256", "training-alignment.json"),
    ("metrics_summary_sha256", "attempt-r1/metrics/summary.json"),
    ("comparison_completion_sha256", "attempt-r1/comparison/completion.json"),
):
    assert marker[record] == sha(path)
train = read("training-result.json")
rank = read("training-r1/rank0.json")
align = read("training-alignment.json")
gen = read("generation/final/generation.json")
metric = read("attempt-r1/metrics/summary.json")
best = read("training-r1/best_selection.json")
comp = read("attempt-r1/comparison/summary.json")
assert train["completed_training_step"] == rank["global_step"] == 8214 and rank["epoch"] == 4.0
assert list(zip(*train["validation_losses"]))[0] == (2053, 4107, 6160, 8214)
step, loss = min(train["validation_losses"], key=lambda pair: (pair[1], pair[0]))
assert train["best_eval_loss"] == best["value"] == loss
assert str(step) == Path(train["best_checkpoint"]).name.removeprefix("checkpoint-")
assert best["export_matches_selected_checkpoint_tensors"]
assert gen["prediction_binding"]["adapter_sha256"] == train["adapter_sha256"]
assert gen["checkpoint_manifest_sha256"] == train["adapter_manifest_sha256"]
assert metric["generation_completion_sha256"] == sha("generation/final/completion.json")
assert status["generation_chunk_candidates"] == [f"{i:06d}" for i in range(699)]
assert gen["assigned_users"] == metric["users_per_condition"] == comp["users"] == 22363
assert gen["committed_chunks"] == 699 and metric["condition_count"] == 5 and comp["beams"] == 20
assert marker["run_commit"] == train["run_commit"] == rank["run_commit"] == gen["RUN_COMMIT"]
assert comp["status"] == "PASS_APRIME_COMPARISON" and align["status"] == "PASS"

with ZipFile(args.b_archive) as z:
    b_rank = json.loads(z.read("B/run/training-r1/rank0.json"))
    b_gen = json.loads(z.read("B/run/generation/final/generation.json"))
    b_eval = json.loads(z.read("B/run/attempt-r1/metrics/evaluation-config.json"))
    for row in align["actual_row_stream"]:
        path = f"B/run/training-r1/epoch{row['epoch']}_rows.json"
        assert hashlib.sha256(z.read(path)).hexdigest() == row["B_sha256"] == row["A_prime_sha256"]
        assert row["rows"] == 131424
    assert len(align["actual_row_stream"]) == 4 and align["directly_matched_logged_microbatches"] == 312
    for name in align["equal_rank_fields"] + ["effective_ds", "sample_flow", "deepspeed_requested"]:
        assert rank[name] == b_rank[name], name
    ignored = set(align["train_arguments_ignored"])
    assert {k: v for k, v in rank["training_arguments"].items() if k not in ignored} == {
        k: v for k, v in b_rank["training_arguments"].items() if k not in ignored}
    assert rank["initialization"] == b_rank["initialization"]
    assert rank["attention"] == b_rank["attention"] | {"mode": "causal"}
    for name in ("generation", "versions", "allowed_callback_sha256", "tokenizer", "author_sources", "frozen_entry_sha256"):
        assert gen[name] == b_gen[name], name
    assert gen["attention_runtime"] == b_gen["attention_runtime"] | {
        "mode": "causal", "bidirectional_mask_calls": 0}
    a_eval = read("attempt-r1/metrics/evaluation-config.json")
    assert a_eval == b_eval | {
        "user_axis": "insertion order of frozen Beauty.inter.json", "original_run_commit": marker["run_commit"]}
    assert gen["backend"] == b_gen["backend"] == "eager"

for label in ("A′", "B"):
    for condition, row in comp["runs"][label]["conditions"].items():
        assert (row["users"], row["candidates"]) == (22363, 447260)
        assert row["max_per_user_delta"] == row["max_point_delta"] == 0.0
        assert row["input_trace_sha256"] == comp["input_traces_sha256"][condition]
        assert row["candidate_diagnostics"]["20"]["duplicates"] == 0
assert [r["identity_inputs_exact_candidate_match"] for r in comp["runs"]["A′"]["conditions"].values()] == [0,640,6,6,0]

table, headers = rows("attempt-r1/comparison/metrics.csv")
effect, _ = rows("attempt-r1/comparison/effects.csv")
assert len(table) == 15 and len(headers) == 18 and len(effect) == 368
points = {(r["model"], r["condition"], key): float(r[key]) for r in table for key in headers[2:]}
with args.a_metrics.open("rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == comp["runs"]["A"]["sha256"]
with args.a_metrics.open(newline="") as stream:
    for r in csv.DictReader(stream):
        for key in headers[2:]:
            close(points["A", r["condition"], key], float(r[key]))
for row in effect:
    name, condition, metric_name = (row[k] for k in ("comparison", "condition", "metric"))
    if name.startswith("D:"):
        a0, b0 = (points[m,"normal",metric_name] for m in ("A′","B"))
        left, right = (points[m,condition,metric_name] - zero for m,zero in (("A′",a0),("B",b0)))
        close(float(row["relative_normal_change_gap_pp"]), 100*(right/b0 - left/a0))
        assert not row["relative_change_percent"]
    elif ": Shuffle − Normal" in name:
        model = name.split(":")[0]
        left, right = points[model,"normal",metric_name], points[model,condition,metric_name]
    else:
        r_model, l_model = name.split(" − ")
        left, right = points[l_model,condition,metric_name], points[r_model,condition,metric_name]
    close(float(row["left"]), left)
    close(float(row["right"]), right)
    close(float(row["absolute_change"]), right-left)
    close(float(row["percentage_point_change"]), 100*(right-left))
    if row["relative_change_percent"]:
        close(float(row["relative_change_percent"]), 100*(right-left)/left)
    if row["ci95_low"]:
        assert float(row["ci95_low"]) <= right-left <= float(row["ci95_high"])

boot = comp["bootstrap"]
assert (boot["seed"], boot["replicates"]) == (20261113,5000)
validation = {
    "status": "PASS",
    "job_id": marker["job_id"], "run_commit": marker["run_commit"],
    "latest_observation_utc": status["observed_at"],
    "processes_cleaned": runner["cleanup_verified"], "runner_exit_code": runner["exit_code"],
    "wall_seconds": (datetime.fromisoformat(runner["ended_at"])-datetime.fromisoformat(runner["started_at"])).total_seconds(),
    "best_checkpoint_step": step, "best_validation_loss": loss,
    "four_epoch_sample_rows_equal": [row["rows"] for row in align["actual_row_stream"]],
    "matched_training_log_windows": align["directly_matched_logged_microbatches"],
    "formal_raw_metrics_and_per_user_max_difference": 0.0,
    "identical_shuffle_input_rows_equal_to_own_normal": [640,6,6,0],
    "evaluated_raw_candidates_per_run": 5*22363*20,
    "independently_recalculated_effects_from_points": len(effect),
    "bootstrap_report": boot,
}
with args.output.open("x", encoding="utf-8") as stream:
    json.dump(validation, stream, indent=2, ensure_ascii=False)
    stream.write("\n")
print(json.dumps(validation, indent=2, ensure_ascii=False))
