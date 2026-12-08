"""Evaluate one selected E checkpoint using the original route's beam protocol."""

import argparse
import gc
import os
import sys
from pathlib import Path

import torch

from runtime import Stages, json_file, require_disk, restore_parameters
from train import CONDITIONS, load_config, route_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("probe", "formal", "joint-check", "dual-check"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorize-formal", action="store_true")
    parser.add_argument("--selection-validation", action="store_true")
    parser.add_argument("--expected-step", type=int)
    args = parser.parse_args()
    if args.mode == "formal" and not args.authorize_formal:
        parser.error("formal evaluation requires an explicitly authorized launch")
    config = load_config(args.config, args.mode)
    args.output.mkdir(parents=True, exist_ok=False)
    require_disk(args.output, config["disk_floor_gib"])
    monitor = Stages(args.output, config["profile_phases"])
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if state["config"] != config or state["mode"] != args.mode:
        raise ValueError("checkpoint configuration or mode differs")
    if args.expected_step is not None and state["step"] != args.expected_step:
        raise ValueError("Checkpoint step differs from scheduled evaluation")
    if args.selection_validation and (not config.get("external_validation")
            or state["continuation"]["job_id"] != os.environ.get("GRID_JOB_ID")
            or state["continuation"]["route"] != config["route"]):
        raise ValueError("External validation requires a checkpoint from the current managed route")
    monitor.update = state["step"]
    saved = state["parameters"]
    module = route_module(config)
    split = "validation" if args.selection_validation or args.mode != "formal" else "test"
    conditions = ("Normal",) if args.selection_validation else CONDITIONS
    limit = config["validation_rows" if args.selection_validation else "evaluation_rows"]
    json_file(args.output / "effective.json", {
        "mode": args.mode, "split": split, "checkpoint": str(args.checkpoint.resolve()),
        "step": monitor.update, "conditions": conditions, "limit": limit, "pid": os.getpid(),
        "argv": sys.argv,
        "validation_axis_sha256": config.get("validation_axis_sha256") if args.selection_validation else None,
    })
    phase = "normal_selection_validation" if args.selection_validation else "five_condition_evaluation"
    if hasattr(module, "evaluate_checkpoint"):
        config_with_identity = dict(config, checkpoint_identity=state["identity"])
        del state
        gc.collect()
        with monitor.stage(phase):
            results = module.evaluate_checkpoint(
                config_with_identity, saved, split, conditions, limit, args.output)
    else:
        with monitor.stage("load_selected_checkpoint"):
            route = module.Route(config)
            route.train_rows()
            params = {name: p for name, p in route.model.named_parameters() if p.requires_grad}
            restore_parameters(route, params, state, config)
        del state, saved
        gc.collect()
        with monitor.stage(phase):
            results = route.evaluate(split, conditions, limit, args.output)
    if set(results) != set(conditions):
        raise RuntimeError(f"incomplete condition set: {list(results)}")
    json_file(args.output / "summary.json", results)


if __name__ == "__main__":
    main()
