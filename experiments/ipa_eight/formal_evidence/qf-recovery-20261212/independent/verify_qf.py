"""Independent, read-only verification for Instruments Causal DO QF (seed 42).

Inputs: evidence/{attempt-001,attempt-002,reproduction/diagnostic,runner,monitor}, and the
Instruments GRID SID table already exported as a JSON list indexed by item.
Prints a JSON report. Does not import project code, load a model, or use CUDA.
For a live run, only published condition receipts qualify for recomputation.
"""
import argparse
from datetime import datetime, timezone
import csv
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
import struct

UNIT = "grid-instruments-decoder-42-qf"
PARENT = "e73fd021ef48fcf033692c18a43312c65c304713"
RUN = "618acea26328a3b4555c1d536a72ab47ca9dd186"
B0 = "6ddb6fa50101b4870176e5b0d3002bd97f3d81652b88b1d3b7a87e202f2fe2c5"
SID_PT = "0f12825d1de428e8cba9d9827537be229446f0f076effbf6bd695efa42c83015"
SID_JSON = "549748c93ba1a787a3ae9862d2c22bb149ddba7eda74458b26b5d386dbf13d64"
TEST_AXIS = "0f2a67ef5cf9365ce2e677c3dafec6b916de478ae0d21d17ede28593d86966b3"
TRAIN_AXIS = "1b59f958439f203fcff8c0e27a8d4ccd335b22311eea484016ccbf06f26cf5e8"
CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")
SHUFFLES = {
    "S2": ("keep2_shuffle_suffix", [[0, 1, *p] for p in permutations([2, 3])]),
    "S3a": ("shuffle_3", [[*p, 3] for p in permutations(range(3))]),
    "S3b": ("keep1_shuffle_suffix", [[0, *p] for p in permutations([1, 2, 3])]),
    "S4": ("shuffle_4", [list(p) for p in permutations(range(4))]),
}
METRICS = ("recall@5", "recall@10", "ndcg@5", "ndcg@10")
DISCOUNTS = [1 / math.log2(i + 2) for i in range(10)]


def require(yes, *details):
    if not yes:
        raise ValueError(details)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open("rb") as fp:
        return [json.loads(x) for x in fp]


def close(a, b):
    # Same absolute tolerance as formal_grid.check_predictions for FP32 reductions.
    return math.isclose(a, b, abs_tol=1e-7, rel_tol=0)


def ranking(candidates, target, scores, order, k):
    # topk on the full beam. Preserve native tie order separately at each K.
    require(len(set(order)) == len(order) == k and all(0 <= i < 10 for i in order), "bad topk")
    require([scores[i] for i in order] == sorted(scores, reverse=True)[:k], "topk score order")
    n = min(k, candidates.count(target))
    hits = [r for r, i in enumerate(order) if candidates[i] == target]
    recall = len(hits) / max(n, 1)
    gain = sum(DISCOUNTS[r] for r in hits)
    return recall, gain / (sum(DISCOUNTS[:n]) or 1)


def prediction_file(path, receipt, condition, sid, catalog, validation=None):
    record = receipt["predictions"]
    require(record["path"].endswith("/" + path.parent.name + "/" + path.name)
            and path.stat().st_size == record["bytes"], "file binding", path)
    raw, axis = sha256(), sha256()
    seen, tied, invalid, repeated, shuffled = set(), 0, 0, 0, 0
    sums = dict.fromkeys(METRICS, 0.)
    largest = 0.
    with path.open("rb") as fp:
        for rowno, rawrow in enumerate(fp):
            raw.update(rawrow)
            row = json.loads(rawrow)
            user, history, item = row["user_id"], row["history_items"], row["target_item"]
            require(user not in seen and 0 <= item < len(sid) and 1 <= len(history) <= 29
                    and all(0 <= x < len(sid) for x in history), "axis row", rowno)
            seen.add(user)
            key = dict(user_id=user, history_items=history, target_item=item)
            axis.update(json.dumps(key, sort_keys=True, separators=(",", ":")).encode() + b"\n")
            if validation is not None:
                require(validation[rowno] == dict(key, row_idx=rowno, target_sid=sid[item]), "validation", rowno)
            actions, scores = row["candidate_sid"], row["scores"]
            require(len(actions) == len(scores) == 10 and all(len(a) == 4 and
                    all(0 <= word <= 255 for word in a) for a in actions), "beam", rowno)
            require(all(math.isfinite(s) for s in scores) and
                    [struct.pack("<f", s).hex() for s in scores] == row["scores_f32le_hex"]
                    and all(struct.unpack("<f", bytes.fromhex(h))[0] == s
                            for h, s in zip(row["scores_f32le_hex"], scores)), "float32", rowno)
            tied += len(set(scores)) < 10
            repeated += len(set(map(tuple, actions))) < 10
            valid = [tuple(a) in catalog for a in actions]
            require(row["target_sid"] == sid[item] and valid == row["catalog_valid"], "catalog", rowno)
            invalid += valid.count(False)
            perm = row["shuffle_source_positions"]
            if condition == "Normal":
                require(perm is None, "unexpected shuffle", rowno)
            else:
                label, options = SHUFFLES[condition]
                require(len(perm) == len(history), "shuffle length", rowno)
                for pos, chosen in enumerate(perm):
                    token = f"2026|instruments|{user}|{pos}|{label}".encode()
                    n = int(sha256(token).hexdigest(), 16)
                    require(chosen == options[n % len(options)], "wrong shuffle", rowno, pos)
                    shuffled += 1
            for k in (5, 10):
                values = ranking(actions, sid[item], scores, row["topk_indices"][str(k)], k)
                for name, x in zip(("recall", "ndcg"), values):
                    metric = f"{name}@{k}"
                    observed = row["metrics"][metric]
                    require(close(observed, x), "row metric", rowno, metric, observed, x)
                    largest = max(largest, abs(x - observed))
                    sums[metric] += x
    total = len(seen)
    require(total == receipt["metrics"]["users"] == (512 if validation is not None else 27530),
            "user count", path, total)
    require(raw.hexdigest() == record["sha256"], "raw sha256", path)
    if validation is None:
        require(axis.hexdigest() == TEST_AXIS, "test ordering", path)
    mean = {k:v / total for k, v in sums.items()}
    errors = {k:abs(v - receipt["metrics"][k]) for k, v in mean.items()}
    require(max(errors.values()) <= 1e-7, "aggregate", path, errors)
    require(math.isfinite(receipt["metrics"]["loss"]), "loss", path)
    return dict(users=total, predictions_sha256=raw.hexdigest(), axis_sha256=axis.hexdigest(),
                shuffled_positions=shuffled, tied_score_rows=tied, duplicate_beam_rows=repeated,
                invalid_candidates=invalid, recomputed=mean, aggregate_abs_error=errors,
                max_per_user_abs_error=largest)


def check_updates(directory, first, schedule):
    updates = lines(directory / "updates.jsonl")
    starts = lines(directory / "step_starts.jsonl")
    require([a["step"] for a in starts] == list(range(first, first + len(starts))), "step starts")
    require(len(updates) <= len(starts) <= len(updates) + 1, "update/starts")
    if first == 1:
        require(len(updates) == 554 and len(starts) == 555, "failed attempt range")
    else:
        require(1 <= len(updates) <= 46, "continuation range")
    end = 0
    for index, (r, start) in enumerate(zip(updates, starts), first):
        require(r["step"] == index and all(r[k] == start[k] for k in start)
                and r["phase"] == "formal", "update identity", index)
        require(end < r["start_monotonic_ns"] < r["end_monotonic_ns"], "time", index)
        end = r["end_monotonic_ns"]
        require(r["training_row_indices"] == schedule[(index-1)*16:index*16], "train windows", index)
        require(r["groups"] == r["windows"] == r["gold_supervised_weight"] == 16 and
                r["candidate_chunk"] == r["candidates_per_group"] == 10 and
                r["coefficients"] == 640 and r["trainable_tensors_with_grad"] == 105 and
                not r["frozen_tensors_with_grad"], "batch or gradients", index)
        bins = r["reward_counts_percent"]
        require(set(bins) <= {"0","40","70","90","100"} and sum(bins.values()) == 160 and
                bins.get("100", 0) == r["exact"], "QF reward bins", index)
        require(r["lr"] == 5e-5 * min(1., index/30) and 0 <= r["max_abs_ratio_delta"] <= .01 and
                math.isfinite(r["gradient_norm_preclip"]), "LR, replay or grad norm", index)
        want = r["actor"] + .04*r["forward_kl"] + .025*r["gold_ntp"]
        require(math.isfinite(want) and want == r["total_loss"], "objective", index)
    return updates


def check_recovery(evidence, new, old_steps, sid, catalog):
    diag = evidence / "reproduction/diagnostic"
    original = read(diag / "failure-replay.json")
    formal = read(new / "replay-555.json")
    restore = read(diag / "restore.json")
    audit = read(new / "recovery-audit.json")
    require(restore["step"] == 550 and restore["restore_audit"] and audit["restore_audit"] and
            restore["reconstructed"] == audit["parent"] and audit["parent_commit"] == PARENT and
            audit["execution_commit"] == RUN and audit["cursor"] == dict(
                id=UNIT, source_commit=PARENT, method="QF", sample_schedule_sha256=TRAIN_AXIS,
                windows_consumed=8864), "restoration binding")
    rerun = lines(diag / "updates.jsonl")
    omit = {"pid", "wall_sec", "phase", "cuda_peak_reserved_B", "cuda_peak_allocated_B",
            "start_monotonic_ns", "end_monotonic_ns"}
    require(len(rerun)==4 and all({k:v for k,v in newrow.items() if k not in omit} ==
            {k:v for k,v in oldrow.items() if k not in omit}
            for newrow,oldrow in zip(rerun,old_steps[550:554])), "replayed steps")
    require(all(original[k] == formal[k] for k in ("step","slot","row","candidates","old_logp")) and
            (formal["step"],formal["slot"],formal["row"]) == (555,7,124774), "555 replay input")
    control = original["comparisons"]
    expected_failure = control["medium_full_grad1"]["max_vs_old"]
    require(expected_failure == 0.010052144527435303 and
            control["medium_full_grad0"]["max_vs_old"] == expected_failure and
            control["medium_prefix_grad1"]["max_vs_old"] == 0 and
            original["model_start"] == original["model_end"] and
            original["after"] == original["after_error"] == original["after_probes"], "paired controls")
    target = sid[original["input"]["target_item"]]
    require(target == original["target"], "555 target")
    rewards = []
    for candidate in formal["candidates"]:
        reward = 0.
        if tuple(candidate) in catalog:
            for j, weight in enumerate([.4, .3, .2, .1]):
                if candidate[j] != target[j]:
                    break
                reward += weight
        rewards.append(reward)
    require(len(formal["rewards"]) == len(rewards) == len(formal["coefficients"]) ==
            len(formal["ratio"]) == 10, "555 group size")
    center = sum(rewards)/10
    for index, expected in enumerate(rewards):
        coefs = formal["coefficients"][index]
        require(close(formal["rewards"][index],expected) and len(coefs) == 4 and
                all(close(z,expected-center) for z in coefs), "global credit", index)
        require(len(formal["ratio"][index]) == 4, "token count", index)
    maximum = max(abs(x-1) for ratio in formal["ratio"] for x in ratio)
    require(maximum == formal["max_delta"] <= .01, "555 ratio")
    return dict(parent_cursor=550, nonruntime_fields_equal_551_to_554=True,
                formal_continuation_start=555, same_actions_and_old_scores=True,
                QF_rewards_and_global_credit_checked=10, old_error=expected_failure,
                formal_replay_max_abs_ratio_delta=maximum)


def run_binding(evidence, old, new, resumed):
    runner = evidence / "runner"
    request = read(runner / "request.json")
    digest = sha256(json.dumps(request, sort_keys=True, ensure_ascii=False,
                               separators=(",",":")).encode()).hexdigest()
    require(digest == read(runner / "accepted.json")["request_sha256"] ==
            read(runner / "attempt.json")["request_sha256"], "request digest")
    job = read(new/"job.json")
    launch = read(new/"launch.json")
    worker = read(new/"worker.json")
    require(request["job_id"] == launch["job_id"] == job["runner_job_id"] ==
            "ipa-formal-instruments-do-qf-42-20261212-02" and job["attempt"] == 2
            and job["id"] == UNIT and job["method"] == "QF" and
            request["capture_version"] == job["source_commit"] == RUN and
            request["env"]["CUDA_VISIBLE_DEVICES"] == job["gpu_uuid"] and
            launch["regression"]["configuration"] == RUN, "run identity")
    pinned = {i["path"]:i["sha256"] for i in request["inputs"]}
    parent = read(new/"recovery-audit.json")["parent"]
    require(pinned[parent["path"]] == parent["sha256"] and
            pinned[job["parent_attempt"] + "/effective.json"] ==
            sha256((old/"effective.json").read_bytes()).hexdigest(), "input binding")
    require(worker["launcher"] == launch["pid"] == launch["session"] and
            all(x["pid"] == worker["pid"] for x in resumed) and
            read(new/"identity.json")["cwd"] == launch["cwd"] and
            launch["argv"][-1].endswith(f"/{UNIT}/attempt-002"), "worker binding")
    return dict(job_id=job["runner_job_id"], attempt=2, request_sha256=digest,
                supervisor=launch["ppid"], launcher=worker["launcher"], worker=worker["pid"])


def check_monitor(evidence, run, resumed):
    """Use the server monotonic clock, with first formal computation as origin."""
    first = lines(evidence / "attempt-002/step_starts.jsonl")[0]
    gpu = read(evidence / "attempt-002/job.json")["gpu_uuid"]
    history, previous, max_gap, last_bytes, previous_step = [], 0., 0., 0, 554
    for path in sorted((evidence / "monitor").glob("*Z.json")):
        snap = read(path)
        now = (snap["monotonic_ns"] - first["start_monotonic_ns"]) / 1e9
        require(now > previous and now == snap["seconds_from_555"] and snap["first_start"] == first,
                "monitor time origin", path)
        max_gap = max(max_gap, now - previous)
        previous = now
        runner, progress = snap["runner"], snap["progress"]
        require(runner["job_id"] == run["job_id"] and runner["request_sha256"] == run["request_sha256"]
                and not snap["errors"] and not runner["workgroup_observation"]["boot_changed"],
                "runner or errors", path)
        require(progress["id"] == UNIT and progress["pid"] == run["worker"] and
                progress["step"] >= previous_step, "progress", path)
        previous_step = progress["step"]
        update = json.loads(snap["last_update"])
        require(update == resumed[update["step"]-555], "update identity", path)
        cards = list(csv.reader(snap["devices"].splitlines()[1:], skipinitialspace=True))
        apps = list(csv.reader(snap["gpu_apps"].splitlines()[1:], skipinitialspace=True))
        require(len(cards) == 2 and cards[0][1] == gpu and
                all("RTX 4090" in c[2] for c in cards), "devices")
        on_card = {int(pid):int(mib.split()[0]) for pid,device,mib in apps if device == gpu}
        other_pids = {pid:mib for pid,mib in on_card.items() if pid != run["worker"]}
        if runner["status"] == "RUNNING":
            require(runner["supervisor_alive"] and runner["worker_alive"] and runner["workgroup_live"]
                    and runner["exit_code"] is None, "live runner", path)
            members = runner["workgroup_observation"]["owned_live"]
            require({run["launcher"],run["worker"]} <= {m["pid"] for m in members}, "members", path)
            pids = (run["supervisor"], run["launcher"], run["worker"])
            for pid, ppid, session in zip(pids, (1, *pids[:2]), (*pids[:2],run["launcher"])):
                proc = snap["processes"][str(pid)]
                stat = proc["stat"].rsplit(")",1)[1].split()
                require((int(stat[1]),int(stat[3]),int(stat[4])) == (ppid,session,0)
                        and proc["fds"][0] == "/dev/null" and proc["fds"][1] == proc["fds"][2]
                        and proc["fds"][1].endswith(".log"), "detached process", path, pid)
                if pid != run["supervisor"]:
                    require(any(x.endswith(gpu+".lock") for x in proc["locks"]), "lease", path)
            # The canonical lease coordinates participating jobs. Physical co-use
            # must still be reported independently from task health and progress.
            require(on_card.get(run["worker"],0) > 0, "QF worker absent from GPU0", path)
            require(not (set(other_pids) & {m["pid"] for m in members}),
                    "unexpected process from QF workgroup on GPU0", path)
        else:
            require(runner["status"] == "SUCCEEDED" and runner["exit_code"] == 0
                    and runner["cleanup_verified"] and not runner["workgroup_live"],
                    "terminal runner", path)
        file_sizes = {name:info["bytes"] for name,info in snap["files"].items()}
        require(all(any(n.endswith("/"+key) and size for n,size in file_sizes.items())
                    for key in ("last.pt","work.log","updates.jsonl")), "missing artifacts")
        output_bytes = sum(size for n,size in file_sizes.items() if n.endswith(".jsonl") and "/test-" in n)
        require(output_bytes >= last_bytes, "predictions shrank")
        last_bytes = output_bytes
        history.append(dict(utc=snap["utc"], seconds=now, status=runner["status"], step=progress["step"],
                            phase=progress["phase"], selection=progress.get("selection"),
                            condition=progress.get("condition"), finished_receipts=len(snap["conditions"]),
                            predictions_bytes=output_bytes, loss=update["total_loss"],
                            worker_MiB=on_card.get(run["worker"]), other_gpu0_MiB=other_pids,
                            free_MiB=[int(c[5].split()[0]) for c in cards],
                            memory_MiB=[int(c[4].split()[0]) for c in cards],
                            utilization_pct=[int(c[6].split()[0]) for c in cards]))
    require(history, "no monitor records")
    shared = [sample for sample in history if sample["other_gpu0_MiB"]]
    growth = [b["predictions_bytes"] - a["predictions_bytes"] for a,b in zip(history,history[1:])
              if a["other_gpu0_MiB"] and b["other_gpu0_MiB"]]
    return dict(snapshots=history, elapsed_seconds=previous, largest_gap_seconds=max_gap,
                observed_30min=previous >= 1800, physical_isolation_observed=not shared,
                shared_samples=len(shared), prediction_growth_between_shared_samples_B=growth,
                first_shared_at=shared[0]["utc"] if shared else None)


def verify(evidence, sid_file):
    require(sha256(sid_file.read_bytes()).hexdigest() == SID_JSON, "wrong SID export")
    sid = read(sid_file)
    catalog = set(map(tuple, sid))
    require(len(sid) == len(catalog) == 10611, "SID dimensions")
    old, new = (evidence / f"attempt-{i:03}" for i in [1,2])
    config = read(old/"effective.json")
    require(config["source_commit"] == PARENT and read(new/"effective.json") ==
            dict(config, source_commit=RUN), "effective configuration")
    require((config["id"], config["dataset"], config["framework"], config["method"],
             config["seed"], config["candidate_seed"], config["shuffle_seed"],
             config["replay_ratio_tolerance"], config["updates"], config["beam"],
             config["select_metric"], config["evaluation_conditions"]) ==
            (UNIT, "Instruments", "decoder", "QF", 42, 42, 2026, .01, 600, 10,
             "recall@5", list(CONDITIONS)), "protocol")
    identity = read(old/"identity.json")
    recovered = read(new/"identity.json")
    require(identity["assets"] == recovered["assets"] and identity["step_zero"] ==
            recovered["step_zero"] and identity["step_zero"]["sha256"] == B0 and
            identity["step_zero"]["step"] == 5300 and identity["assets"]["semantic_ids"]["sha256"]
            == SID_PT, "B0/data/SID identity")
    require(config["schedule"] == identity["sample_schedule"] == recovered["sample_schedule"]
            and config["schedule"]["identity"] == TRAIN_AXIS and config["test_axis"]["identity"] == TEST_AXIS,
            "frozen axes")
    indices = config["schedule"]["indices"]
    require(len(indices) == len(set(indices)) == 9600 and indices[8871] == 124774, "schedule")
    prior = check_updates(old,1,indices)
    resumed = check_updates(new,555,indices)
    run = run_binding(evidence,old,new,resumed)
    continuation = check_recovery(evidence,new,prior,sid,catalog)
    monitor = check_monitor(evidence,run,resumed)
    last_step = resumed[-1]["step"]
    validation, records = {}, []
    for step in range(100, last_step + 1, 100):
        folder = (old if step <= 500 else new) / f"validation-{step:06}"
        if step == 600 and not (folder / "validation.json").exists():
            break
        receipt = read(folder/"validation.json")
        require(receipt["step"] == step and receipt["score"] == receipt["metrics"]["recall@5"],
                "selection score", step)
        validation[step] = prediction_file(folder/"Normal.jsonl",receipt,"Normal",sid,catalog,
                                           config["validation_axis"])
        records.append(receipt)
    winner = max(records,key=lambda r:(r["score"],-r["step"]))
    selections, checkpoint, evaluation, receipts = {}, {}, {}, {}
    if len(records) == 6:
        selections["best"] = winner
        if winner["step"] != 600:
            selections["last"] = records[-1]
    expected = [(role, c) for role in selections for c in CONDITIONS]
    missing = []
    for role, condition in expected:
        folder = new/f"test-{role}"/condition
        if not (folder/"result.json").exists():
            missing.append([role, condition])
            continue
        receipt = read(folder/"result.json")
        require(receipt["axis"] == config["test_axis"] and receipt["condition"] == condition and
                receipt["checkpoint"]["path"] == selections[role]["checkpoint"], "test receipt")
        require(checkpoint.setdefault(role,receipt["checkpoint"]) == receipt["checkpoint"], "weight")
        if selections[role]["step"] == 300:
            require(receipt["checkpoint"]["sha256"] ==
                    "69e62f7f6974e1547a3715be6a699cfdd208983db6e9a4ee5eac6dc1fd39830a",
                    "old validation winner")
        evaluation[f"{role}/{condition}"] = prediction_file(
            folder/f"{condition}.jsonl",receipt,condition,sid,catalog)
        receipts.setdefault(role,{})[condition] = receipt
    available = {f for f in new.glob("test-*/*/result.json")}
    require(len(available) == len(evaluation), "unexpected test receipt")
    if last_step == 600 and (new/"route_audit.json").is_file():
        ref = read(new/"route_audit.json")
        require(ref == read(new/"first-update-audit.json")["reference"] and
                ref["reference_start_sha256"] == ref["reference_end_sha256"] and
                ref["reference_grad_tensors"] == ref["reference_trainable_parameters"] == 0 and
                ref["reference_eval_mode"], "reference integrity")
    terminal = (new / "result.json").exists()
    if terminal:
        result = read(new/"result.json")
        if (new/"exit.json").exists():
            outcome = read(new/"exit.json")
            require(outcome["pid"] == run["worker"] and outcome["exit_code"] == 0, "worker exit")
        if (evidence/"runner/status.json").exists():
            status = read(evidence/"runner/status.json")
            require(status["job_id"] == run["job_id"] and status["request_sha256"] == run["request_sha256"]
                    and status["status"] == "SUCCEEDED" and status["exit_code"] == 0 and
                    status["cleanup"]["verified"], "runner terminal")
        require(result["id"] == UNIT and result["status"] == "COMPLETE" and result["steps"] == 600
                and result["windows"] == 9600 and len(records) == 6 and not missing and
                result["step_zero"] == identity["step_zero"] and result["selection"] ==
                dict(best=winner,validations=records), "terminal selection")
        require(result["evaluation_aliases"] == dict(best="best", last="last" if "last" in selections else "best")
                and result["evaluation"] == {role:dict(step=r["step"], checkpoint=checkpoint[role],
                    conditions=receipts[role]) for role,r in selections.items()}, "terminal metrics")
        require(result["reference"] == read(new/"route_audit.json") and result["reference"] ==
                read(new/"first-update-audit.json")["reference"], "frozen reference")
    return dict(verified_at_utc=datetime.now(timezone.utc).isoformat(), unit=UNIT,
                source_commits=[PARENT,RUN], execution=run, sid_json_sha256=SID_JSON,
                recovery=continuation, training=dict(original_logged_updates=len(prior),
                resumed_updates=len(resumed), counted_updates=last_step, counted_windows=last_step*16,
                last_loss=resumed[-1]["total_loss"], old_max=max(u["max_abs_ratio_delta"] for u in prior),
                resumed_max=max(u["max_abs_ratio_delta"] for u in resumed)),
                validation=validation, best_step=winner["step"] if len(records) == 6 else None,
                checkpoints=checkpoint, evaluation=evaluation, pending_conditions=missing,
                completed_test_user_records=sum(v["users"] for v in evaluation.values()),
                monitor=monitor, terminal_result_verified=terminal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("sid", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--require-30min", action="store_true")
    parser.add_argument("--require-physical-isolation", action="store_true",
                        help="Additional diagnostic, independent of the requested health check.")
    args = parser.parse_args()
    report = verify(args.evidence,args.sid)
    if args.require_30min:
        require(report["monitor"]["observed_30min"], "monitoring incomplete")
    if args.require_physical_isolation:
        require(report["monitor"]["physical_isolation_observed"], "unexpected GPU0 process",
                report["monitor"]["first_shared_at"])
    if args.require_complete:
        require(report["terminal_result_verified"], "formal result still pending")
    print(json.dumps(report, indent=2, allow_nan=False))
