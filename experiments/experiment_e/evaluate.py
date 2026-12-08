"""Evaluate one selected E checkpoint using the original route's beam protocol."""

import argparse
import gc
from pathlib import Path

import torch

from runtime import Stages, json_file, require_disk, restore_parameters
from train import CONDITIONS, load_config, route_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("probe", "formal"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorize-formal", action="store_true")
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
    monitor.update = state["step"]
    saved = state["parameters"]
    module = route_module(config)
    split = "validation" if args.mode == "probe" else "test"
    json_file(args.output / "effective.json", {
        "mode": args.mode, "split": split, "checkpoint": str(args.checkpoint),
        "step": monitor.update, "conditions": CONDITIONS, "limit": config["evaluation_rows"],
    })
    if hasattr(module, "evaluate_checkpoint"):
        config_with_identity = dict(config, checkpoint_identity=state["identity"])
        del state
        gc.collect()
        with monitor.stage("five_condition_evaluation"):
            results = module.evaluate_checkpoint(
                config_with_identity, saved, split, CONDITIONS, config["evaluation_rows"], args.output)
    else:
        with monitor.stage("load_selected_checkpoint"):
            route = module.Route(config)
            route.train_rows()
            params = {name: p for name, p in route.model.named_parameters() if p.requires_grad}
            restore_parameters(route, params, state, config)
        del state, saved
        gc.collect()
        with monitor.stage("five_condition_evaluation"):
            results = route.evaluate(split, CONDITIONS, config["evaluation_rows"], args.output)
    if set(results) != set(CONDITIONS):
        raise RuntimeError(f"incomplete condition set: {list(results)}")
    json_file(args.output / "summary.json", results)


if __name__ == "__main__":
    main()
