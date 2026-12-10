"""Check the frozen formal GRID paths without creating a formal result."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.ipa_eight.config import CONDITIONS, METHODS
from experiments.ipa_eight.formal_grid import (
    DATASETS, FRAMEWORKS, METRICS, check_predictions, effective_config, new_best,
    row_digest, select_test_checkpoints, test_records, training_schedule,
)


def job(dataset, framework, method, commit):
    return {"id": f"check-{dataset}-{framework}-{method}", "dataset": dataset,
            "family": "grid", "framework": framework, "seed": 42,
            "method": method, "source_commit": commit}


def check_static(commit):
    configs = [effective_config(job(dataset, framework, method, commit))
               for dataset in DATASETS for framework in FRAMEWORKS for method in METHODS]
    assert len({(c["unit"], c["method"]) for c in configs}) == 72
    assert len({c["assets"]["checkpoint_sha256"] for c in configs}) == 9
    for dataset in DATASETS:
        branch = [c for c in configs if c["dataset"] == dataset]
        assert len({c["validation_axis_sha256"] for c in branch}) == 1
        assert len({c["schedule"]["identity"] for c in branch}) == 1
        schedule = branch[0]["schedule"]["indices"]
        assert len(set(schedule)) == len(schedule) == 9600
        assert max(schedule) < branch[0]["schedule"]["training_rows"]
        assert branch[0]["test_axis"]["users"] == branch[0]["assets"]["test_users"]
    assert len({c["validation_axis_sha256"] for c in configs}) == 3
    assert len({c["schedule"]["identity"] for c in configs}) == 3
    for config in configs:
        assert (config["group"], config["candidate_chunk"], config["batch"]) == (10, 10, 16)
        assert (config["updates"], config["warmup"], config["validate_every"]) == (600, 30, 100)
        assert config["validation_rows"] == 512 and config["evaluation_rows"] is None
        assert config["select_metric"] == "recall@5" and config["maximize"] is True
        assert config["training_condition"] == "Normal" and config["evaluation_conditions"] == list(CONDITIONS)
        assert config["optimizer"] == "Adam" and config["lr"] == 5e-5 and config["grad_clip"] == 1.0
        assert config["lambda_ntp"] == 0.025 and config["beta"] == 0.04 and config["epsilon"] == 0.2
        assert config["replay_ratio_tolerance"] == 0.01
    first = {"step": 100, "score": 0.3}
    tied = {"step": 200, "score": 0.3}
    last = {"step": 600, "score": 0.4}
    assert new_best(new_best(None, first), tied) is first
    assert new_best(first, last) is last
    assert select_test_checkpoints(last, first) == ({"best": first, "last": last}, {"best": "best", "last": "last"})
    assert select_test_checkpoints(last, last) == ({"best": last}, {"best": "best", "last": "best"})
    selection = job("Beauty", "ed", "PU", commit)
    for invalid in ({"seed": 43}, {"dataset": "Sports"}, {"method": "E"}, {"framework": "llama"}):
        try:
            effective_config({**selection, **invalid})
        except ValueError:
            pass
        else:
            raise AssertionError(f"out-of-scope configuration accepted: {invalid}")
    metrics = {name: 0.25 for name in METRICS}
    record = {"user_id": 1, "history_items": [2], "target_item": 3}
    digest = row_digest([record], SimpleNamespace(row_key=lambda row: row))
    predictions = {
        **record, "candidate_sid": [[1, 2, 3, 4]] * 10, "target_sid": [1, 2, 3, 4],
        "scores": [-10.0] * 10, "scores_f32le_hex": ["000020c1"] * 10,
        "catalog_valid": [True] * 10, "metrics": metrics,
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "Normal.jsonl"
        path.write_text(json.dumps(predictions) + "\n")
        good = {**metrics, "users": 1}
        check_predictions(path, good, 1, digest)
        for report, count, identity in ((good, 2, digest), (good, 1, "wrong"),
                                        ({**good, "recall@5": 0.5}, 1, digest)):
            try:
                check_predictions(path, report, count, identity)
            except ValueError:
                pass
            else:
                raise AssertionError("incomplete or misaggregated native evaluation accepted")
    return {"configurations": len(configs), "grid_b0s": 9, "axes": 3,
            "tie_and_best_last": True, "native_prediction_validation": True}


def actual_compute(config, out, device):
    import numpy as np
    import torch
    from experiments.experiment_e.runtime import Stages, json_file, restore, save
    from experiments.ipa_eight.grid_route import Route
    from experiments.ipa_eight.lifecycle.compile_workers import close_compile_workers
    from experiments.ipa_eight.probe import (
        changed, frozen_versions, make_optimizer, seed_all, state_copy, train_update,
    )

    config = {**config, "device": device, "regression": True}
    out.mkdir(parents=True, exist_ok=False)
    json_file(out / "effective.json", config)

    def reseed():
        if device == "cuda":
            return seed_all(config)
        seed = config["seed"]
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        return torch.Generator().manual_seed(config["candidate_seed"])

    # Existing checkpoint schema requires a CUDA state key. CPU-only regression
    # exercises the other serialized fields and records the CUDA field as a stub.
    cuda_state = nullcontext() if device == "cuda" else patch.multiple(
        torch.cuda, get_rng_state=lambda: torch.empty(0, dtype=torch.uint8),
        set_rng_state=lambda _: None,
    )
    with cuda_state, close_compile_workers():
        reseed()
        route = Route(config)
        rows = route.train_rows()
        schedule = training_schedule(rows, route, config)
        assert schedule == config["schedule"]
        route.model.train()
        params = {name: param for name, param in route.model.named_parameters() if param.requires_grad}
        baseline = state_copy(params)
        frozen = frozen_versions(route.model)
        generator = reseed()
        optimizer = make_optimizer(config, params)
        stages = Stages(out, False)
        checkpoint = out / "checkpoint.pt"
        cursor = {"id": config["id"], "windows_consumed": config["batch"], "schedule": schedule["identity"]}
        updates = []
        for step in (1, 2):
            for group in optimizer.param_groups:
                group["lr"] = config["lr"] * step / config["warmup"]
            stages.update = step
            start = (step - 1) * config["batch"]
            indices = schedule["indices"][start:start + config["batch"]]
            metrics = train_update(route, rows, indices, optimizer, params, generator, config, stages, out,
                                   measurement={"phase": "real-short-regression"})
            assert sum(metrics["reward_counts_percent"].values()) == config["batch"] * config["group"]
            assert 0 <= metrics["nonzero_coefficients"] <= metrics["coefficients"]
            updates.append(metrics)
            if step == 1:
                save(checkpoint, route, params, optimizer, generator, step, config, None, cursor)
                with torch.no_grad():
                    next(iter(params.values())).add_(1)
                assert restore(checkpoint, route, params, optimizer, generator, config, cursor,
                               audit=True) == (1, None)
        changed_names = changed(params, baseline)
        assert changed_names and frozen_versions(route.model) == frozen
        count = config["validation_rows"]
        val_dir = out / "validation"
        val = route.evaluate("validation", ("Normal",), count, val_dir)["Normal"]
        val_rows = [{k: row[k] for k in ("user_id", "history_items", "target_item")}
                    for row in config["validation_axis"]]
        val_identity = row_digest(val_rows, SimpleNamespace(row_key=lambda row: row))
        check_predictions(val_dir / "Normal.jsonl", val, count, val_identity)
        subset = test_records(route)[:8]
        axis = row_digest(subset, route)
        metrics = route.evaluate("test", CONDITIONS, len(subset), out / "test")
        for condition in CONDITIONS:
            check_predictions(out / "test" / f"{condition}.jsonl", metrics[condition], len(subset), axis)
        report = {"validation": val, "bounded_test": metrics,
                  "checkpoint_restore": "parameters, optimizer, Torch, Python, NumPy and candidate RNG",
                  "cuda_rng_verified": device == "cuda",
                  "parameter_changes": changed_names, "reference": route.audit(), "updates": updates,
                  "gpu": torch.cuda.get_device_name() if device == "cuda" else None}
    json_file(out / "check.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--gpu-out", type=Path)
    destination.add_argument("--cpu-out", type=Path)
    parser.add_argument("--dataset", default="Beauty", choices=DATASETS)
    parser.add_argument("--framework", default="ed", choices=FRAMEWORKS)
    parser.add_argument("--method", default="PU", choices=METHODS)
    args = parser.parse_args()
    report = {"static": check_static(args.commit)}
    if args.gpu_out or args.cpu_out:
        config = effective_config(job(args.dataset, args.framework, args.method, args.commit))
        device = "cuda" if args.gpu_out else "cpu"
        report[device] = actual_compute(config, args.gpu_out or args.cpu_out, device)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
