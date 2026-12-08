"""Strict state reload in a fresh process, without running another update."""

import argparse
from pathlib import Path

import torch

from runtime import Stages, json_file, restore
from train import create_optimizer, load_config, route_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    config = load_config(args.config, "probe")
    monitor = Stages(args.output)
    with monitor.stage("fresh_b0"):
        route = route_module(config).Route(config)
        route.train_rows()
        params = {name: p for name, p in route.model.named_parameters() if p.requires_grad}
        optimizer = create_optimizer(config, params)
    generator = torch.Generator(device="cuda")
    with monitor.stage("strict_checkpoint_restore"):
        step, best = restore(args.checkpoint, route, params, optimizer, generator, config)
    with monitor.stage("state_readback"):
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        for name, parameter in params.items():
            if not torch.equal(parameter.detach().cpu(), saved["parameters"][name]):
                raise ValueError(f"parameter differs after fresh strict restore: {name}")
        loaded_opt = optimizer.state_dict()
        if len(loaded_opt["state"]) != len(params):
            raise ValueError("missing Adam parameter states after fresh restore")
        for key, values in loaded_opt["state"].items():
            for field, value in values.items():
                if not torch.equal(value.cpu(), saved["optimizer"]["state"][key][field]):
                    raise ValueError(f"optimizer tensor differs after fresh strict restore: {key}/{field}")
        assert torch.equal(generator.get_state(), saved["candidate_rng"])
        assert torch.equal(torch.cuda.get_rng_state(), saved["cuda_rng"])
        assert torch.equal(torch.get_rng_state(), saved["cpu_rng"])
    json_file(args.output / "reloaded.json", {
        "step": step, "best": best, "trainable_tensors_verified": len(params),
        "optimizer_tensor_entries_verified": sum(len(s) for s in loaded_opt["state"].values()),
        "candidate_cuda_cpu_rng_verified": True,
    })


if __name__ == "__main__":
    main()
