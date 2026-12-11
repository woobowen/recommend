"""Check formal LLaMA config, stage recovery, and optionally the live LETTER assets on CPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from unittest.mock import patch

from . import formal_llama
from .config import METHODS


def spec(method="QU"):
    return {
        "family": "llama", "framework": "llama", "dataset": "Instruments", "seed": 42,
        "method": method, "id": f"{formal_llama.UNIT}-{method.lower()}", "commit": "f" * 40,
    }


def check_pipeline(root, config):
    first, retry = root / "first", root / "retry"
    first.mkdir()
    retry.mkdir()
    (first / "pipeline.lock").touch()
    calls = []

    def mock_stage(directory, request):
        phase, step, condition = request["phase"], request["step"], request["condition"]
        calls.append((phase, step, condition))
        if phase == "train":
            file = directory / "last.pt"
            file.write_text(f"fixture checkpoint {step}")
            checkpoint = {"file": str(file), "step": step, "bytes": file.stat().st_size,
                          "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
            assert step == 64 or request["previous"]["checkpoint"]["step"] == step - 64
            return {"checkpoint": checkpoint, "request": request, "windows_consumed": step * 4}
        if phase == "validation" and step == 128 and directory.is_relative_to(first):
            raise formal_llama.PhaseProcessError("fixture OOM", kind="CUDA_OOM", retryable=True)
        raw = directory / "predictions.jsonl"
        raw.touch()
        users = config["validation_rows"] if phase == "validation" else config["test_users"]
        # Ties must preserve the earliest checkpoint, fixing the best at step 64.
        metric = {"users": users, "candidates": users * 20, "hit@5": 0.1}
        return {"metrics": {condition or "Normal": metric}, "request": request, "predictions": str(raw)}

    initial = formal_llama.Pipeline(first, config)
    with patch.object(initial, "launch", side_effect=mock_stage):
        try:
            initial.run()
        except formal_llama.PhaseProcessError:
            pass
        else:
            raise AssertionError("fixture failure was swallowed")
    previous = (first / "pipeline.json").read_bytes()
    assert len(initial.record["stages"]) == 3 and not (first / "result.json").exists()
    resumed = formal_llama.Pipeline(retry, config, first)
    with patch.object(resumed, "launch", side_effect=mock_stage):
        successful = resumed.run()
    assert (first / "pipeline.json").read_bytes() == previous
    assert successful["status"] == "COMPLETE"
    assert successful["updates"] == 384 and successful["training_windows"] == 1536
    assert successful["selected"]["best"]["step"] == 64
    assert successful["selected"]["last"]["step"] == 384
    assert [v["checkpoint"]["step"] for v in successful["selected"]["validations"]] == list(range(64, 385, 64))
    assert list(successful["test"]) == list(formal_llama.CONDITIONS)
    assert all(v["request"]["checkpoint"]["step"] == 64 for v in successful["test"].values())
    assert [step for phase, step, _ in calls if phase == "train"] == list(range(64, 385, 64))
    assert calls.count(("validation", 128, None)) == 2
    assert len(resumed.record["stages"]) == 17
    resume = formal_llama.read_json(retry / "resume.json")
    assert resume["last_committed_step"] == 128 and resume["last_committed_window"] == 512
    return {"committed_train_segments": 6, "validations": 6, "conditions": 5,
            "retry_reuses_completed_segments": True, "best_tie_step": 64, "retained_last_step": 384}


def check_exit_recovery(root, config):
    first, retry, wrong_method, empty, restart = (root / name for name in
                                                  ("interrupted", "adopt", "wrong-method", "empty", "restart"))
    for attempt in (first, retry, wrong_method, empty, restart):
        attempt.mkdir()
    (first / "pipeline.lock").touch()
    original = formal_llama.Pipeline(first, config)
    stage = first / "stages" / "train-000064"
    stage.mkdir(parents=True)
    request = {**original.identity, "phase": "train", "step": 64, "condition": None, "previous": None}
    checkpoint = stage / "last.pt"
    checkpoint.write_text("fixture")
    receipt = {
        "request": request, "windows_consumed": 256,
        "checkpoint": {"step": 64, "file": str(checkpoint), "bytes": checkpoint.stat().st_size,
                       "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()},
    }
    exit_receipt = {"request": request, "exit_code": 0, "timed_out": False}
    formal_llama.atomic_json(stage / "receipt.json", receipt)
    formal_llama.atomic_json(stage / "stage_exit.json", exit_receipt)
    resumed = formal_llama.Pipeline(retry, config, first)
    with patch.object(resumed, "launch", side_effect=AssertionError("committed child was relaunched")):
        recovered = resumed.stage("train", 64, previous=None)
    assert recovered["checkpoint"] == receipt["checkpoint"]
    assert recovered["adopted_from"]["stage_receipt"] == str(stage / "receipt.json")
    assert not original.record["stages"]

    invalid_config = formal_llama.effective_config(spec("Beam-QU"))
    try:
        formal_llama.Pipeline(wrong_method, invalid_config, first)
    except ValueError:
        pass
    else:
        raise AssertionError("cross-method recovery was accepted")

    formal_llama.atomic_json(empty / "job.json", spec())
    assert not formal_llama.Pipeline(restart, config, empty).record["stages"]
    return {"adopted_success_after_parent_interruption": True,
            "cross_method_retry_rejected": True, "empty_first_attempt_recovers": True}


def check_phase_gate(root, config):
    output = root / "gate-test"
    output.mkdir()
    directory = output / "stage"
    directory.mkdir()
    module = root / "ipa_formal_fixture_worker.py"
    module.write_text(
        "import json, os, pathlib, sys\n"
        "request = pathlib.Path(sys.argv[-1])\n"
        "value = json.loads(request.read_text())\n"
        "if value.get('force_failure'):\n"
        "    sys.exit(7)\n"
        "receipt = dict(request=value, process_group=os.getpgrp(), "
        "marker=os.environ['IPA_FORMAL_ATTEMPT'])\n"
        "(request.parent / 'receipt.json').write_text(json.dumps(receipt))\n"
    )
    settings = {**config, "assets": {**config["assets"], "python": sys.executable}}
    pipeline = formal_llama.Pipeline(output, settings)
    harness = {"phase": "train", "step": 64, "condition": None}
    device = "GPU-00000000-0000-0000-0000-000000000000"
    marker = "fixture-owner"
    gate = output / "phase_request.json"
    permit = output / "phase_admit.json"
    root_env = os.environ.get("PYTHONPATH")
    py_path = os.pathsep.join([str(root), root_env] if root_env else [str(root)])
    result = {}

    def start():
        try:
            result["receipt"] = pipeline.launch(directory, harness)
        except BaseException as exc:
            result["exception"] = exc

    with (patch.object(formal_llama, "WORKER_MODULE", module.stem),
          patch.dict(os.environ, {"PYTHONPATH": py_path, "CUDA_VISIBLE_DEVICES": device,
                                  "IPA_FORMAL_ATTEMPT": marker})):
        worker = threading.Thread(target=start, daemon=True)
        formal_llama.atomic_json(permit, {"token": "stale"})
        worker.start()
        deadline = time.monotonic() + 5
        while not gate.is_file() and time.monotonic() < deadline:
            time.sleep(0.03)
        request = formal_llama.read_json(gate)
        assert formal_llama.read_json(output / "status.json")["status"] == "WAITING_PHASE"
        assert not (directory / "launch.json").exists()
        assert request["min_free_mib"] == 20500
        formal_llama.atomic_json(permit, {
            "token": request["token"], "gpu_uuid": device, "free_mib": 24000,
        })
        worker.join(5)
        if "exception" in result:
            raise result["exception"]
        assert not worker.is_alive() and not gate.exists()
        assert result["receipt"]["process_group"] == os.getpgrp()
        assert result["receipt"]["marker"] == marker
        failed = output / "failed-stage"
        failed.mkdir()
        pipeline.supervised = False
        try:
            pipeline.launch(failed, dict(harness, force_failure=True))
        except formal_llama.PhaseProcessError as error:
            assert error.exit_code == 7 and not error.retryable
        else:
            raise AssertionError("stage subprocess failure was swallowed")
        assert formal_llama.read_json(failed / "stage_exit.json")["exit_code"] == 7
        assert not (failed / "receipt.json").exists()
    return {"stale_token_ignored": True, "valid_token_launches_one_child": True,
            "child_preserves_process_group_and_scheduler_marker": True,
            "subprocess_nonzero_exit_captured": 7}


def check_method_routes(root, configs):
    import torch

    from experiments.experiment_e.runtime import Stages
    from .check_benchmark_worker import FixtureRoute
    from .objective import beam, sample
    from .probe import make_optimizer, train_update
    from .review_checks import check_candidate_records

    class InstrumentedRoute(FixtureRoute):
        def __init__(self):
            super().__init__()
            self.calls = []

        def beam(self, row, group):
            self.calls.append("beam")
            return beam(self, row, group)

        def sample(self, row, group, generator):
            self.calls.append("sample")
            return sample(self, row, group, generator)

    checks = []
    torch.set_num_threads(1)
    for method, config in configs.items():
        path = root / method
        path.mkdir()
        # The immutable formal effective config is passed unchanged to the
        # production update. The evidence checker examines this fixture's one
        # update using a separate receipt with its scoped update count.
        formal_llama.atomic_json(path / "effective.json", dict(config, updates=1))
        route = InstrumentedRoute()
        params = dict(route.model.named_parameters())
        initial = {name: p.detach().clone() for name, p in params.items()}
        reference = {name: p.detach().clone() for name, p in route.b0.named_parameters()}
        optim = make_optimizer(config, params)
        stages = Stages(path, enabled=False)
        stages.update = 1
        rng = torch.Generator().manual_seed(config["candidate_seed"])
        with (patch.object(torch.cuda, "max_memory_allocated", return_value=0),
              patch.object(torch.cuda, "max_memory_reserved", return_value=0),
              patch("builtins.print")):
            update = train_update(route, [(0, 3), (1, 5), (2, 9), (3, 11)], [0, 1, 2, 3],
                                  optim, params, rng, config, stages, path)
        rollout = "beam" if method.startswith("Beam-") else "sample"
        assert route.calls == [rollout] * config["batch"]
        assert update["candidate_chunk"] == 5 and update["candidates_per_group"] == 20
        assert any(not torch.equal(initial[name], p) for name, p in params.items())
        assert all(torch.equal(reference[name], p) and p.grad is None for name, p in route.b0.named_parameters())
        check_candidate_records(path, (route.catalog, None))
        checks.append({"method": method, "rollout": rollout, "max_abs_ratio_delta": update["max_abs_ratio_delta"],
                       "candidate_groups": update["groups"], "checked_independent_credit_oracle": True,
                       "actor_parameter_update_and_reference_frozen": True})
    return checks


def check_assets(config):
    # This optional branch uses the previously verified LETTER environment.
    # It loads the original tokenizer and reads asset metadata and hashes on CPU.
    from experiments.experiment_e.llama_route import beam_inputs, beam_row, fixed_assets, freeze_validation_axis
    from .formal_llama_worker import continuation, lr_at_step, schedule

    indices = schedule(config, 131837)
    digest = hashlib.sha256(json.dumps(indices, separators=(",", ":")).encode()).hexdigest()
    assert digest == config["training_schedule_sha256"] and len(set(indices)) == 1536
    assert continuation(config, digest, 64)["windows_consumed"] == 256
    assert lr_at_step(config, 1) == config["lr"] * (1.0 / config["warmup"])
    assert lr_at_step(config, 24) == lr_at_step(config, 384) == config["lr"]
    fresh_axis = freeze_validation_axis(config)
    assert fresh_axis["rows"] == config["validation_axis"]

    assets = fixed_assets(config)
    validation, val_offset, _ = beam_inputs(assets, "validation")
    test, test_offset, _ = beam_inputs(assets, "test")
    assert val_offset == 2 and test_offset == 1
    assert len(validation) == len(test) == config["test_users"]
    witnesses = []
    for index in (0, config["test_users"] // 2, config["test_users"] - 1):
        val_row = beam_row(assets, validation, val_offset, index)
        test_row = beam_row(assets, test, test_offset, index)
        assert val_row["user_id"] == test_row["user_id"]
        assert test_row["history_item_ids"][-1] == val_row["target_item_id"]
        witnesses.append({"row_idx": index, "test_history_includes_validation_target": True})
    return {
        "training_schedule_sha256": digest, "distinct_training_windows": len(indices),
        "fresh_frozen_validation_axis_rows": len(fresh_axis["rows"]),
        "validation_axis_sha256": config["validation_axis_sha256"],
        "validation_target_offset": val_offset, "test_target_offset": test_offset,
        "test_users": len(test), "split_boundary_witnesses": witnesses, "assets": assets.identity,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", action="store_true", help="also check actual LETTER assets and schedule on CPU")
    parser.add_argument("--method-routes", action="store_true", help="run one CPU fixture update per method with Torch")
    args = parser.parse_args()
    target = spec()
    configs = {method: formal_llama.effective_config(spec(method)) for method in METHODS}
    config = configs["QU"]
    for method, effective in configs.items():
        assert effective == dict(config, method=method, job_id=spec(method)["id"])
    assert len({formal_llama.config_digest(effective) for effective in configs.values()}) == 8
    for changed in ({"method": "PU"}, {"method": "unsupported"}, {"seed": 43}, {"dataset": "Beauty"},
                    {"b0_step": 8192}, {"b0": "other.json"}, {"validation_axis": "other.json"},
                    {"source_commit": "a" * 40}):
        try:
            formal_llama.effective_config({**target, **changed})
        except ValueError:
            continue
        raise AssertionError(f"invalid formal experiment accepted: {changed}")
    with tempfile.TemporaryDirectory(prefix="ipa-llama-formal-") as tmp:
        root = Path(tmp)
        checks = {"formal_config": {"updates": config["updates"], "training_windows": 1536,
                                    "metric": config["select_metric"], "b0_step": 8240,
                                    "validation_axis_sha256": config["validation_axis_sha256"],
                                    "method_config_sha256": {method: formal_llama.config_digest(effective)
                                                             for method, effective in configs.items()}},
                  "fixture_pipeline": check_pipeline(root, config), "fixture_gate": check_phase_gate(root, config),
                  "fixture_exit_recovery": check_exit_recovery(root, config)}
        if args.method_routes:
            checks["cpu_fixture_method_routes"] = check_method_routes(root, configs)
    if args.assets:
        checks["cpu_live_assets"] = check_assets(config)
    print(json.dumps(checks, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
