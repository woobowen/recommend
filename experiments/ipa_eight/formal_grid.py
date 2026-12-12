"""Run one authorized GRID IPA experiment with the native formal protocol."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.ipa_eight.config import CONDITIONS, E, HERE, METHODS, read_json, units


DATASETS = ("Beauty", "Instruments", "Toys")
FRAMEWORKS = ("ed", "causal-ed", "decoder")
MODE = "ipa-grid-formal"
CHECKPOINT_INTERVAL = 25
METRICS = ("recall@5", "recall@10", "ndcg@5", "ndcg@10")


def dataset_units(dataset):
    return [f"grid-{dataset.lower()}-{framework}-42" for framework in FRAMEWORKS]


def effective_config(job, with_axis=True):
    dataset = job["dataset"]
    framework = job["framework"]
    method = job["method"]
    commit = job.get("source_commit", job.get("commit", ""))
    if (job["family"] != "grid" or dataset not in DATASETS or framework not in FRAMEWORKS
            or job["seed"] != 42 or method not in METHODS):
        raise ValueError("job is outside the authorized GRID matrix")
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or job.get("commit", commit) != commit:
        raise ValueError("formal GRID requires a full execution commit")
    name = f"grid-{dataset.lower()}-{framework}-42"
    unit = units()[name]
    if unit.get("blocked") or unit["route"] != "grid" or unit.get("settings"):
        raise ValueError(f"unresolved GRID unit or override: {name}")
    if any(unit[key] != job[key] for key in ("dataset", "seed", "framework")):
        raise ValueError("matrix row and archive inventory differ")
    source = read_json(E / "grid.json")
    config = {key: source[key] for key in (
        "route", "group", "candidate_chunk", "batch", "seed", "candidate_seed",
        "shuffle_seed", "optimizer", "lr", "betas", "adam_eps", "weight_decay",
        "grad_clip", "lambda_ntp", "beta", "epsilon", "disk_floor_gib",
        "select_metric", "maximize",
    )}
    config.update({key: source["formal"][key] for key in (
        "updates", "warmup", "validate_every", "validation_rows", "evaluation_rows",
        "profile_phases", "stage_timeout_seconds",
    )})
    config.update(
        id=job["id"], source_commit=commit, mode=MODE, unit=name, method=method,
        framework=framework, dataset=dataset, assets=unit["assets"],
        training_condition="Normal", evaluation_conditions=list(CONDITIONS), beam=10,
        replay_ratio_tolerance=0.01, record_reward_histogram=True,
        training_precision="native FP32",
    )
    binding = {
        "unit": name, "b0": config["assets"]["checkpoint"], "b0_step": config["assets"]["checkpoint_step"],
        "test_users": config["assets"]["test_users"], "optimizer_updates": config["updates"],
        "batch": config["batch"], "group": config["group"],
    }
    if any(job.get(key, value) != value for key, value in binding.items()):
        raise ValueError("formal GRID job metadata differs from the effective archive binding")
    if with_axis:
        value = job.get("validation_axis") or HERE / "formal_grid_axes" / f"{dataset.lower()}.json"
        path = Path(value)
        raw = path.read_bytes()
        axis = json.loads(raw)
        expected_binding = {
            "dataset": dataset, "seed": job["seed"], "unit_ids": dataset_units(dataset),
            "route": "grid", "split": "validation",
        }
        if any(axis[key] != value for key, value in expected_binding.items()):
            raise ValueError("frozen validation axis belongs to another GRID unit")
        records = axis["rows"]
        if len(records) != config["validation_rows"] or len({row["user_id"] for row in records}) != len(records):
            raise ValueError("frozen GRID validation must contain 512 distinct rows")
        config.update(
            validation_axis_sha256=hashlib.sha256(raw).hexdigest(), validation_axis=records,
            axis_file=str(path.resolve()), schedule=axis["schedule"], test_axis=axis["test_axis"],
        )
    return config


def row_digest(rows, route):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(route.row_key(row), sort_keys=True, separators=(",", ":")).encode() + b"\n")
    return digest.hexdigest()


def training_schedule(rows, route, config):
    import torch

    count = config["updates"] * config["batch"]
    if len(rows) < count:
        raise ValueError("formal GRID budget exceeds one pass over native window population")
    generator = torch.Generator().manual_seed(config["seed"])
    indices = torch.randperm(len(rows), generator=generator)[:count].tolist()
    return {
        "selection": "first 9600 indices of E formal seed-42 torch.randperm of native windows",
        "training_rows": len(rows), "indices": indices,
        "identity": row_digest((rows[i] for i in indices), route),
        "min_history_items": min(route.history_length(rows[index]) for index in indices),
        "max_history_items": max(route.history_length(rows[index]) for index in indices),
    }


def test_records(route):
    from experiments.experiment_e.grid_route import TrainingRow, WINDOW_ITEMS

    return [TrainingRow(uid, sequence[-WINDOW_ITEMS:-1], sequence[-1])
            for uid, sequence in route._interaction_rows("test")]


def file_record(path):
    from experiments.experiment_e.grid_route import sha256

    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}


def check_predictions(path, metrics, expected_count, expected_identity):
    digest = hashlib.sha256()
    totals = dict.fromkeys(METRICS, 0.0)
    seen = set()
    count = 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            count += 1
            seen.add(row["user_id"])
            members = ("candidate_sid", "scores", "scores_f32le_hex", "catalog_valid")
            if any(len(row[key]) != 10 for key in members):
                raise ValueError(f"incomplete native beam-10 predictions: {path}:{count}")
            if any(len(sid) != 4 for sid in [row["target_sid"], *row["candidate_sid"]]):
                raise ValueError(f"incomplete native SID: {path}:{count}")
            for name in METRICS:
                value = row["metrics"][name]
                if not 0 <= value <= 1:
                    raise ValueError(f"invalid {name}: {path}:{count}")
                totals[name] += value
            key = {name: row[name] for name in ("user_id", "history_items", "target_item")}
            digest.update(json.dumps(key, sort_keys=True, separators=(",", ":")).encode() + b"\n")
    if count != expected_count or len(seen) != count or metrics["users"] != count:
        raise ValueError(f"incomplete or duplicate users in {path}: {count}/{expected_count}")
    if expected_identity != digest.hexdigest():
        raise ValueError(f"wrong user, history, target, or row order in {path}")
    if any(not math.isclose(metrics[k], totals[k] / count, rel_tol=0.0, abs_tol=1e-7)
           for k in METRICS):
        raise ValueError(f"raw per-user metrics differ from native aggregates in {path}")


def new_best(best, record):
    if best is None or record["score"] > best["score"]:
        return record
    return best


def record_progress(out, job, phase, step, **details):
    from experiments.experiment_e.runtime import json_file

    json_file(out / "progress.json", {
        "id": job["id"], "phase": phase, "step": step, "target_step": 600,
        "windows_consumed": step * 16, "pid": os.getpid(), "unix": time.time(), **details,
    })


def validation(route, config, job, out, step):
    from experiments.experiment_e.runtime import json_file

    destination = out / f"validation-{step:06d}"
    record_progress(out, job, "validation", step)
    normal = route.evaluate("validation", ("Normal",), config["validation_rows"], destination)["Normal"]
    axis = [{k: row[k] for k in ("user_id", "history_items", "target_item")}
            for row in config["validation_axis"]]
    axis_hash = hashlib.sha256(b"".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        for row in axis
    )).hexdigest()
    check_predictions(destination / "Normal.jsonl", normal, len(axis), axis_hash)
    record = {"step": step, "score": normal[config["select_metric"]], "metrics": normal,
              "predictions": file_record(destination / "Normal.jsonl"),
              "checkpoint": str(out / f"step-{step:06d}.pt")}
    json_file(destination / "validation.json", record)
    return record


def select_test_checkpoints(last, best):
    if last["step"] == best["step"]:
        return {"best": best}, {"best": "best", "last": "best"}
    return {"best": best, "last": last}, {"best": "best", "last": "last"}


def evaluation(route, config, job, out, params, options, attempts):
    import torch
    from experiments.experiment_e.runtime import json_file, require_disk, restore_parameters

    expected = config["test_axis"]
    result = {}
    for name, selected in options.items():
        checkpoint = Path(selected["checkpoint"])
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        expected_config = config
        if job.get("qf_reconstruction") and selected["step"] < 555:
            from .qf_recovery import verified_parent
            expected_config = verified_parent(config, checkpoint, selected["step"])
        if state["config"] != expected_config or state["step"] != selected["step"]:
            raise ValueError("selected GRID checkpoint belongs to another step or configuration")
        restore_parameters(route, params, state, config)
        del state
        checkpoint_info = file_record(checkpoint)
        result[name] = {"step": selected["step"], "checkpoint": checkpoint_info, "conditions": {}}
        for condition in CONDITIONS:
            if (out / "pause.request").exists():
                return None
            destination = out / f"test-{name}" / condition
            require_disk(out, config["disk_floor_gib"])
            record_progress(out, job, "evaluation", config["updates"],
                            checkpoint=selected["step"], condition=condition, selection=name)
            cached = next((attempt / f"test-{name}" / condition / "result.json"
                           for attempt in attempts
                           if (attempt / f"test-{name}" / condition / "result.json").is_file()), None)
            if cached is not None:
                receipt = read_json(cached)
                if (receipt["condition"] != condition or receipt["checkpoint"] != checkpoint_info
                        or receipt["axis"] != expected or receipt["predictions"] !=
                        file_record(Path(receipt["predictions"]["path"]))):
                    raise ValueError(f"previous GRID condition no longer matches {cached}")
            else:
                metrics = route.evaluate("test", (condition,), config["evaluation_rows"], destination)[condition]
                path = destination / f"{condition}.jsonl"
                check_predictions(path, metrics, expected["users"], expected["identity"])
                receipt = {"condition": condition, "metrics": metrics, "axis": expected,
                           "checkpoint": checkpoint_info, "predictions": file_record(path)}
                json_file(destination / "result.json", receipt)
            result[name]["conditions"][condition] = receipt
    return result


def run(job, config, out):
    import torch
    from experiments.experiment_e.runtime import (
        Stages, json_file, require_disk, restore, save,
    )
    from experiments.ipa_eight import grid_route
    from experiments.ipa_eight.probe import (
        changed, frozen_versions, make_optimizer, seed_all, state_copy, train_update,
    )

    record_progress(out, job, "loading", 0)
    require_disk(out, config["disk_floor_gib"])
    seed_all(config)
    route = grid_route.Route(config)
    rows = route.train_rows()
    schedule = training_schedule(rows, route, config)
    if schedule != config["schedule"]:
        raise ValueError("live train population or formal sample schedule differs from frozen inputs")
    resolved_axis = grid_route.e_grid.validation_manifest(
        grid_route.e_grid.validation_rows(route.data, route.sid, config["validation_rows"]), route.sid)
    if resolved_axis != config["validation_axis"]:
        raise ValueError("live validation axis differs from the frozen input")
    route.model.train()
    params = {name: param for name, param in route.model.named_parameters() if param.requires_grad}
    if not params or any(param.dtype != torch.float32 for param in params.values()):
        raise ValueError("expected nonempty native GRID FP32 trainable parameters")
    generator = seed_all(config)
    optimizer = make_optimizer(config, params)
    frozen = frozen_versions(route.model)
    stages = Stages(out, config["profile_phases"])
    json_file(out / "identity.json", {
        "id": job["id"], "argv": sys.argv, "python": sys.executable, "host": platform.node(),
        "cwd": os.getcwd(), "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name(), "assets": route.identity, "sample_schedule": schedule,
        "step_zero": route.identity["checkpoint"], "attempt": job.get("attempt"),
    })

    def continuation(step):
        return {
            "id": job["id"], "source_commit": config["source_commit"], "method": config["method"],
            "sample_schedule_sha256": schedule["identity"], "windows_consumed": step * config["batch"],
        }

    state = {"best": None, "validations": []}
    attempts = []
    completed = 0
    previous = job.get("resume_from")
    if previous:
        checkpoint = Path(previous).resolve() / "last.pt"
        resume_config = config
        if job.get("qf_reconstruction"):
            from .qf_recovery import verified_parent
            checkpoint = Path(previous) / "reconstructed-554.pt"
            resume_config = verified_parent(config, checkpoint, 554)
        if checkpoint.is_file():
            record_progress(out, job, "restoring", 0)
            metadata = torch.load(checkpoint, map_location="cpu", weights_only=False)
            resume_step = metadata["step"]
            del metadata
            cursor = continuation(resume_step)
            cursor["source_commit"] = resume_config["source_commit"]
            completed, state = restore(checkpoint, route, params, optimizer, generator, resume_config,
                                       cursor, audit=True)
            if job.get("qf_reconstruction"):
                if completed != 554:
                    raise ValueError("Expected verified state immediately before update 555")
                json_file(out / "recovery-audit.json", {
                    "parent": file_record(checkpoint), "parent_commit": resume_config["source_commit"],
                    "execution_commit": config["source_commit"], "cursor": cursor, "restore_audit": True,
                    "parameter_tensors": len(params), "optimizer_states": len(optimizer.state),
                })
            expected_validations = list(range(config["validate_every"], completed + 1, config["validate_every"]))
            if [record["step"] for record in state["validations"]] != expected_validations:
                raise ValueError("GRID resume validation history does not match the saved cursor")
            expected_lr = config["lr"] * min(1.0, completed / config["warmup"])
            if any(group["lr"] != expected_lr for group in optimizer.param_groups):
                raise ValueError("GRID resume learning rate does not match the saved cursor")
            if state["best"] != max(state["validations"], key=lambda row: row["score"], default=None):
                raise ValueError("GRID resume state has wrong validation winner")
            save(out / "last.pt", route, params, optimizer, generator, completed, config, state,
                 continuation(completed))
        elif job.get("qf_reconstruction"):
            raise FileNotFoundError(checkpoint)
        history = Path(previous) / "resume.json"
        attempts = [str(Path(previous).resolve()), *(read_json(history)["prior_attempts"] if history.is_file() else [])]
        json_file(out / "resume.json", {"previous": previous, "prior_attempts": attempts,
                                       "checkpoint_restored": checkpoint.is_file(), "step": completed})
    baseline = state_copy(params) if completed < config["updates"] else None
    for step in range(completed + 1, config["updates"] + 1):
        record_progress(out, job, "training", step - 1)
        require_disk(out, config["disk_floor_gib"])
        stages.update = step
        for group in optimizer.param_groups:
            group["lr"] = config["lr"] * min(1.0, step / config["warmup"])
        start = (step - 1) * config["batch"]
        indices = schedule["indices"][start:start + config["batch"]]
        metrics = train_update(route, rows, indices, optimizer, params, generator, config, stages, out,
                               measurement={"phase": "formal", "pid": os.getpid()})
        if step == completed + 1:
            changed_names = changed(params, baseline)
            if not changed_names or frozen_versions(route.model) != frozen:
                raise ValueError("GRID trainable/frozen state does not match first optimizer update")
            json_file(out / "first-update-audit.json", {
                "step": step, "changed_parameter_tensors": changed_names,
                "frozen_model_parameter_versions_unchanged": True, "reference": route.audit(),
            })
            del baseline
        record_progress(out, job, "training", step, last_update=metrics)
        if step % config["validate_every"] == 0:
            result = validation(route, config, job, out, step)
            state["best"] = new_best(state["best"], result)
            state["validations"].append(result)
            save(Path(result["checkpoint"]), route, params, optimizer, generator, step, config, state,
                 continuation(step))
        pause = (out / "pause.request").exists()
        if step % CHECKPOINT_INTERVAL == 0 or pause:
            record_progress(out, job, "checkpoint", step)
            save(out / "last.pt", route, params, optimizer, generator, step, config, state, continuation(step))
        if pause:
            record_progress(out, job, "paused", step)
            return {"id": job["id"], "status": "PAUSED", "step": step, "checkpoint": str(out / "last.pt")}

    if frozen_versions(route.model) != frozen:
        raise ValueError("GRID frozen parameters changed during formal training")
    audit = route.audit()
    json_file(out / "route_audit.json", audit)
    last = state["validations"][-1]
    options, aliases = select_test_checkpoints(last, state["best"])
    del optimizer
    results = evaluation(route, config, job, out, params, options, [Path(item) for item in attempts])
    if results is None:
        record_progress(out, job, "paused", config["updates"])
        return {"id": job["id"], "status": "PAUSED", "step": config["updates"],
                "checkpoint": str(out / "last.pt")}
    record_progress(out, job, "complete", config["updates"])
    return {
        "status": "COMPLETE", "id": job["id"], "steps": config["updates"],
        "windows": config["updates"] * config["batch"], "step_zero": route.identity["checkpoint"],
        "selection": state, "evaluation": results, "evaluation_aliases": aliases, "reference": audit,
    }


def main():
    import torch
    from experiments.experiment_e.runtime import json_file
    from experiments.ipa_eight.lifecycle.compile_workers import close_compile_workers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    job = read_json(args.job_spec)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or visible != job.get("gpu_uuid") or torch.cuda.device_count() != 1:
        raise RuntimeError("formal GRID requires the requested UUID-bound GPU")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "worker.claim").open("x") as claim:
        claim.write(f"{job['id']} {os.getpid()}\n")
    config = effective_config(job)
    json_file(out / "effective.json", config)
    try:
        with close_compile_workers():
            result = run(job, config, out)
    except torch.OutOfMemoryError as error:
        json_file(out / "failure.json", {
            "id": job["id"], "kind": "CUDA_OUT_OF_MEMORY", "retryable": True,
            "resume_safe": True, "checkpoint_available": (out / "last.pt").is_file(),
            "error": str(error),
        })
        raise
    json_file(out / "result.json", result)


if __name__ == "__main__":
    main()
