"""Run one formal IPA LETTER A0 method and commit its complete stages."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import time
import uuid
from pathlib import Path

from .config import CONDITIONS, E, HERE, METHODS, read_json

UNIT = "llama-letter-instruments-a0-42"
VALIDATION_USERS = 512
TEST_USERS = 24772
# Based on IPA mixed training (~21,600 MiB at the board with two
# GRID workers) and E native BF16 validation/test (~22.2–22.3k MiB board).
MIN_FREE_MIB = {"train": 20500, "validation": 22700, "evaluation": 22700}
TIMEOUT_SECONDS = {"train": 12 * 3600, "validation": 3 * 3600, "evaluation": 30 * 3600}
WORKER_MODULE = "experiments.ipa_eight.formal_llama_worker"
# Independently read back against the formal E seed-42 LETTER training axis.
TRAIN_SCHEDULE_SHA256 = "f914da2042dd1c5c77ae544940957990625377bb12321925a0d032fd57ec4c53"


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def effective_config(spec):
    expected = {"family": "llama", "framework": "llama", "dataset": "Instruments", "seed": 42}
    if any(spec.get(field) != value for field, value in expected.items()):
        raise ValueError("Expected the approved Instruments LETTER A0 seed-42 route")
    method = spec.get("method")
    commit = spec.get("commit", "")
    if (method not in METHODS or spec.get("id") != f"{UNIT}-{method.lower()}"
            or not re.fullmatch(r"[0-9a-f]{40}", commit)
            or spec.get("source_commit", commit) != commit):
        raise ValueError("Expected a matching IPA method, experiment ID, and complete source commit")
    metadata = {"unit": UNIT, "b0_step": 8240, "test_users": TEST_USERS,
                "optimizer_updates": 384, "batch": 4, "group": 20}
    if any(spec.get(key, value) != value for key, value in metadata.items()):
        raise ValueError("Job matrix entry differs from the effective formal experiment")

    config = read_json(E / "llama.json")
    asset_path = E / config.pop("asset_file")
    if (HERE / spec.get("b0", asset_path)).resolve() != asset_path.resolve():
        raise ValueError("Formal experiment requires the original LETTER A0 B0 manifest")
    assets = read_json(asset_path)
    axis_path = E / config.pop("validation_axis_file")
    if (HERE / spec.get("validation_axis", axis_path)).resolve() != axis_path.resolve():
        raise ValueError("Job matrix requested a different frozen validation axis")
    axis_raw = axis_path.read_bytes()
    axis = json.loads(axis_raw)
    formal = config.pop("formal")
    for mode in ("probe", "capacity", "joint-check", "dual-check"):
        config.pop(mode)
    config.update(formal)
    # The surrounding formal IPA supervisor manages real stage-specific
    # deadlines and permission to execute; E's old queue ceilings are inapplicable.
    for key in ("timeout_seconds", "evaluation_timeout_seconds", "queue_timeout_seconds",
                "stage_timeout_seconds", "diagnostic_rows"):
        config.pop(key)
    required = {
        "route": "llama", "seed": 42, "candidate_seed": 42, "shuffle_seed": 42,
        "updates": 384, "batch": 4, "group": 20, "candidate_chunk": 5,
        "optimizer": "AdamW", "lr": 1e-5, "warmup": 24, "grad_clip": 1.0,
        "lambda_ntp": 0.1, "beta": 0.04, "epsilon": 0.2,
        "validate_every": 64, "validation_rows": VALIDATION_USERS,
        "evaluation_rows": None, "select_metric": "hit@5", "maximize": True,
        "external_validation": True, "profile_phases": False,
    }
    if any(config[key] != value for key, value in required.items()):
        raise ValueError("E inherited configuration differs from the approved IPA formal settings")
    rows = axis["rows"]
    indexes = [i * TEST_USERS // VALIDATION_USERS for i in range(VALIDATION_USERS)]
    if (assets["baseline_step"] != 8240 or axis["route"] != "llama"
            or axis["split"] != "validation" or axis["available_users"] != TEST_USERS
            or [row["row_idx"] for row in rows] != indexes
            or len({row["user_id"] for row in rows}) != VALIDATION_USERS):
        raise ValueError("Original LETTER A0 B0 or frozen seed-42 validation axis differs")
    config.update(
        assets=assets, mode="ipa-formal", unit=UNIT, method=method,
        dataset=spec["dataset"], framework=spec["framework"],
        source_commit=spec["commit"], job_id=spec["id"],
        replay_ratio_tolerance=0.001, record_reward_histogram=True,
        training_condition="Normal", validation_axis=rows,
        validation_axis_sha256=hashlib.sha256(axis_raw).hexdigest(),
        training_schedule_sha256=TRAIN_SCHEDULE_SHA256,
        evaluation_conditions=list(CONDITIONS), test_users=TEST_USERS,
        evaluation_beam=20, phase_timeout_seconds=TIMEOUT_SECONDS,
        phase_min_free_mib=MIN_FREE_MIB, disk_floor_gib=64,
    )
    return config


def select_checkpoint(best, checkpoint, score):
    if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid native Normal hit@5")
    if best is None or score > best["score"]:
        return {**checkpoint, "score": score}
    return best


class PhaseProcessError(RuntimeError):
    def __init__(self, message, *, kind, retryable=False, exit_code=None):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.exit_code = exit_code


class Pipeline:
    def __init__(self, output, config, resume_from=None, *, supervised=True):
        self.output = output
        self.config = config
        self.supervised = supervised
        self.identity = {"job_id": config["job_id"], "config_sha256": config_digest(config)}
        self.record_file = output / "pipeline.json"
        self.effective_path = output / "effective.json"
        self.previous = None
        if self.record_file.is_file():
            self.record = read_json(self.record_file)
        elif resume_from is not None:
            previous = resume_from.resolve(strict=True)
            if (previous == output or previous.parent != output.parent
                    or (previous / "result.json").exists()):
                raise ValueError("Cannot retry the same attempt or retry an already completed run")
            self.record = self.read_predecessor(previous)
            self.previous = previous
        else:
            self.record = {**self.identity, "stages": {}}
        if any(self.record.get(key) != value for key, value in self.identity.items()):
            raise ValueError("Retry changed the effective experiment or execution commit")
        if self.effective_path.is_file() and read_json(self.effective_path) != config:
            raise ValueError("Attempt configuration changed")
        if self.previous is not None:
            self.record_resume()
        atomic_json(self.effective_path, config)
        atomic_json(self.record_file, self.record)

    def record_resume(self):
        stages = self.record["stages"]
        committed_steps = [item["checkpoint"]["step"] for name, item in stages.items()
                           if name.startswith("train-")]
        unfinished = []
        for path in sorted((self.previous / "stages").glob("*")):
            if path.name in stages:
                continue
            progress = path / "worker_progress.json"
            updates = path / "updates.jsonl"
            outcome = path / "stage_exit.json"
            unfinished.append({
                "directory": str(path), "progress": read_json(progress) if progress.is_file() else None,
                "updates_log": str(updates) if updates.is_file() else None,
                "exit_receipt": str(outcome) if outcome.is_file() else None,
            })
        cursor = max(committed_steps, default=0)
        atomic_json(self.output / "resume.json", {
            **self.identity, "previous_attempt": str(self.previous),
            "committed_stages": list(stages), "last_committed_step": cursor,
            "last_committed_window": cursor * self.config["batch"],
            "unfinished_stages": unfinished,
            "counting": "Only accepted stage receipts contribute update windows or evaluation rows.",
        })

    def read_predecessor(self, previous):
        pipeline = previous / "pipeline.json"
        if pipeline.is_file():
            with (previous / "pipeline.lock").open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                return read_json(pipeline)
        spec = read_json(previous / "job.json")
        if (effective_config(spec) != self.config or spec.get("resume_from")
                or (previous / "stages").exists()):
            raise ValueError("Missing predecessor pipeline for an attempt with a continuation or stage history")
        return {**self.identity, "stages": {}}

    def stage(self, phase, step, condition=None, **inputs):
        name = f"{phase}-{step:06d}" + (f"-{condition}" if condition else "")
        directory = self.output / "stages" / name
        request = {**self.identity, "phase": phase, "step": step, "condition": condition, **inputs}
        if name in self.record["stages"]:
            receipt = self.record["stages"][name]
        else:
            receipt = self.recover_exited_stage(name, request)
            if receipt is None:
                directory.mkdir(parents=True, exist_ok=False)
                receipt = self.launch(directory, request)
        if receipt["request"] != request:
            raise ValueError(f"Stage {name} returned a different effective request")
        if phase == "train":
            checkpoint = receipt["checkpoint"]
            path = Path(checkpoint["file"])
            if step != checkpoint["step"] or path.stat().st_size != checkpoint["bytes"]:
                raise ValueError(f"Completed stage {name} lacks its committed checkpoint")
            if receipt["windows_consumed"] != step * self.config["batch"]:
                raise ValueError("Completed training stage reported an inconsistent data cursor")
        else:
            key = condition or "Normal"
            users = self.config["validation_rows"] if phase == "validation" else self.config["test_users"]
            metric = receipt["metrics"]
            if (set(metric) != {key} or metric[key]["users"] != users
                    or metric[key]["candidates"] != users * self.config["evaluation_beam"]
                    or not Path(receipt["predictions"]).is_file()):
                raise ValueError(f"Incomplete native predictions and denominators for {name}")
        if name not in self.record["stages"]:
            self.record["stages"][name] = receipt
            atomic_json(self.record_file, self.record)
        return receipt

    def recover_exited_stage(self, name, request):
        if self.previous is None:
            return None
        directory = self.previous / "stages" / name
        exit_path = directory / "stage_exit.json"
        if not exit_path.is_file():
            return None
        outcome = read_json(exit_path)
        if outcome["request"] != request:
            raise ValueError(f"Prior stage {name} was not requested with the same inputs")
        if outcome["exit_code"] != 0 or outcome["timed_out"]:
            return None
        receipt_path = directory / "receipt.json"
        return {**read_json(receipt_path), "adopted_from": {
            "stage_exit": str(exit_path), "stage_receipt": str(receipt_path),
        }}

    def launch(self, directory, request):
        phase = request["phase"]
        token = uuid.uuid4().hex
        permit = {
            **self.identity, "token": token, "phase": phase, "step": request["step"],
            "condition": request["condition"], "min_free_mib": self.config["phase_min_free_mib"][phase],
            "requested_unix": time.time(),
        }
        gate = self.output / "phase_request.json"
        admission = self.output / "phase_admit.json"
        atomic_json(directory / "request.json", request)
        argv = [self.config["assets"]["python"], "-B", "-m", WORKER_MODULE,
                "--effective", str(self.effective_path),
                "--request", str(directory / "request.json")]
        if self.supervised:
            atomic_json(self.output / "status.json", {**permit, "status": "WAITING_PHASE"})
            atomic_json(gate, permit)
            while True:
                ack = read_json(admission) if admission.exists() else {}
                if ack.get("token") == token:
                    if (ack["gpu_uuid"] != os.environ.get("CUDA_VISIBLE_DEVICES")
                            or ack["free_mib"] < permit["min_free_mib"]):
                        raise ValueError("Supervisor admitted the wrong device or insufficient GPU memory")
                    break
                time.sleep(1)
        try:
            launch_receipt = {**permit, "status": "RUNNING_PHASE", "started_unix": time.time(),
                              "argv": argv, "cwd": os.getcwd(), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                              "stage_dir": str(directory)}
            with (directory / "worker.log").open("x", encoding="utf-8") as log:
                with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT) as child:
                    launch_receipt["pid"] = child.pid
                    atomic_json(directory / "launch.json", launch_receipt)
                    atomic_json(self.output / "status.json", launch_receipt)
                    timed_out = False
                    try:
                        code = child.wait(timeout=self.config["phase_timeout_seconds"][phase])
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        child.terminate()
                        try:
                            code = child.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            code = child.wait()
            atomic_json(directory / "stage_exit.json", {
                "request": request, "pid": launch_receipt["pid"], "exit_code": code,
                "timed_out": timed_out, "ended_unix": time.time(),
            })
            if timed_out:
                raise PhaseProcessError(f"{phase} step {request['step']} timed out",
                                        kind="PHASE_TIMEOUT", retryable=True, exit_code=code)
            if code:
                details = directory / "failure.json"
                retryable = details.is_file() and read_json(details).get("kind") == "CUDA_OUT_OF_MEMORY"
                raise PhaseProcessError(f"{phase} step {request['step']} exited {code}. See {directory}",
                                        kind="CUDA_OOM" if retryable else "WORKER_FAILURE",
                                        retryable=retryable, exit_code=code)
            return read_json(directory / "receipt.json")
        finally:
            if self.supervised:
                gate.unlink(missing_ok=True)

    def run(self):
        best = None
        previous = None
        validations = []
        for step in range(self.config["validate_every"], self.config["updates"] + 1,
                          self.config["validate_every"]):
            trained = self.stage("train", step, previous=previous)
            checkpoint = trained["checkpoint"]
            validated = self.stage("validation", step, checkpoint=checkpoint)
            metric = self.config["select_metric"]
            score = validated["metrics"]["Normal"][metric]
            best_next = select_checkpoint(best, checkpoint, score)
            selection = {"checkpoint": checkpoint, "score": score, "metric": metric,
                         "previous_best": best, "best": best_next,
                         "validation_axis_sha256": self.config["validation_axis_sha256"],
                         "metrics": validated["metrics"], "predictions": validated["predictions"]}
            atomic_json(self.output / f"selection-{step:06d}.json", selection)
            validations.append(selection)
            best = best_next
            previous = selection
        selected = {"best": best, "last": checkpoint, "metric": metric, "validations": validations}
        atomic_json(self.output / "selected.json", selected)
        tests = {condition: self.stage("evaluation", best["step"], condition, checkpoint=best)
                 for condition in self.config["evaluation_conditions"]}
        result = {
            "status": "COMPLETE", "id": self.config["job_id"], **self.identity,
            "source_commit": self.config["source_commit"], "method": self.config["method"],
            "updates": self.config["updates"],
            "training_windows": self.config["updates"] * self.config["batch"],
            "selected": selected, "test": tests, "completed_unix": time.time(),
        }
        atomic_json(self.output / "result.json", result)
        atomic_json(self.output / "status.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-spec", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    spec = read_json(args.job_spec)
    config = effective_config(spec)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "pipeline.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            resume_path = Path(spec["resume_from"]) if spec.get("resume_from") else None
            if (output / "result.json").is_file():
                result = read_json(output / "result.json")
                if (result["id"] != spec["id"] or result["status"] != "COMPLETE"
                        or result["config_sha256"] != config_digest(config)):
                    raise ValueError("Existing success belongs to a different experiment")
                return
            Pipeline(output, config, resume_path).run()
        except Exception as exc:
            failure = {"status": "FAILED", "id": spec["id"], "type": type(exc).__name__,
                       "message": str(exc), "retryable": getattr(exc, "retryable", False),
                       "kind": getattr(exc, "kind", type(exc).__name__),
                       "stage_exit_code": getattr(exc, "exit_code", None),
                       "resume_safe": (output / "pipeline.json").is_file(),
                       "failed_unix": time.time()}
            atomic_json(output / "failure.json", failure)
            atomic_json(output / "status.json", failure)
            raise


if __name__ == "__main__":
    main()
