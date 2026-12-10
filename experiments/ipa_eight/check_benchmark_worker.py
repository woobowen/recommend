"""Check benchmark instrumentation and bounded scheduling without loading a model or GPU."""

import argparse
from contextlib import contextmanager, redirect_stderr
import io
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments.experiment_e.runtime import Stages

from .benchmark_worker import benchmark_schedule, effective_config, schedule_receipt
from .lifecycle.compile_workers import close_compile_workers
from .probe import make_optimizer, schedule, train_update


class FixtureRoute:
    def __init__(self):
        self.model = torch.nn.Linear(3, 12)
        torch.manual_seed(42)
        self.model.reset_parameters()
        self.b0 = torch.nn.Linear(3, 12)
        self.b0.load_state_dict(self.model.state_dict())
        self.b0.requires_grad_(False)
        self.active = self.model
        self.supports = tuple(torch.arange(3) for _ in range(4))
        self.catalog = set(product(range(3), repeat=4)) - {(2, 1, 0, 2)}

    @contextmanager
    def policy(self):
        yield

    @contextmanager
    def reference(self):
        self.active = self.b0
        try:
            yield
        finally:
            self.active = self.model

    def action_logits(self, row, ids):
        logits = []
        for position in range(4):
            prefix = ids[:, :position].float().sum(dim=1)
            inputs = torch.stack((torch.ones_like(prefix), prefix / 8, prefix * 0 + row[1] / 30), dim=-1)
            logits.append(self.active(inputs)[:, 3 * position:3 * (position + 1)])
        return logits

    @staticmethod
    def row_key(row):
        return row

    @staticmethod
    def history_length(row):
        return row[1]

    @staticmethod
    def target(row):
        return [row[0] % 3] * 4

    @staticmethod
    def gold_weight(row):
        return 1

    def gold(self, row):
        target = torch.tensor(self.target(row))
        logits = torch.cat(self.action_logits(row, target.view(1, -1)))
        return torch.nn.functional.cross_entropy(logits, target, reduction="sum")


def example(config, rows, inputs, out, detailed):
    route = FixtureRoute()
    params = dict(route.model.named_parameters())
    initial = {name: value.detach().clone() for name, value in params.items()}
    optimizer = make_optimizer(config, params)
    rng = torch.Generator().manual_seed(config["candidate_seed"])
    stages = Stages(out, enabled=False)
    out.mkdir()
    with patch.object(torch.cuda, "max_memory_allocated", return_value=0), patch.object(
            torch.cuda, "max_memory_reserved", return_value=0):
        for step in range(1, 5):
            stages.update = step
            optimizer.param_groups[0]["lr"] = config["lr"] * min(1.0, step / config["warmup"])
            train_update(route, rows, inputs[step - 1], optimizer, params, rng, config, stages, out,
                         measurement=None if detailed else {"phase": "warmup" if step == 1 else "measure"})
    assert any(not torch.equal(initial[name], value) for name, value in params.items())
    records = [json.loads(line) for line in (out / "updates.jsonl").read_text().splitlines()]
    return params, optimizer.state_dict(), rng.get_state(), records


def check_compile_close():
    owner = "torch._inductor.async_compile"
    events = []
    with patch.dict(sys.modules, {owner: SimpleNamespace(shutdown_compile_workers=lambda: events.append("closed"))}):
        with close_compile_workers():
            events.append("work")
    assert events == ["work", "closed"]

    def failing_shutdown():
        raise OSError("fixture shutdown failure")

    stderr = io.StringIO()
    with patch.dict(sys.modules, {owner: SimpleNamespace(shutdown_compile_workers=failing_shutdown)}):
        with redirect_stderr(stderr):
            try:
                with close_compile_workers():
                    raise ValueError("original worker failure")
            except ValueError as error:
                assert str(error) == "original worker failure"
            else:
                raise AssertionError("original worker exception disappeared")
        assert "fixture shutdown failure" in stderr.getvalue()
        try:
            with close_compile_workers():
                pass
        except OSError as error:
            assert str(error) == "fixture shutdown failure"
        else:
            raise AssertionError("cleanup error on normal path disappeared")


def main():
    check_compile_close()
    rows = [(i, 1 + i % 29) for i in range(3648)]
    with TemporaryDirectory() as name:
        root = Path(name)
        profile = root / "profile.json"
        profile.write_text(json.dumps({"warmup_updates": 1, "max_updates": 90,
                                       "evaluation_rows": 8, "save_checkpoint": False}))
        results = []
        for method in ("QLU", "Beam-QU"):
            args = argparse.Namespace(unit="grid-beauty-ed-42", method=method,
                                      commit="cpu-fixture", profile=profile)
            config = effective_config(args)
            route = FixtureRoute()
            inputs = benchmark_schedule(rows, route, config)
            assert len(inputs) == config["updates"] + 1 == 91
            assert all(len(batch) == config["batch"] for batch in inputs)
            assert inputs[:2] == schedule(rows, route, config)
            assert inputs[:5] == benchmark_schedule(rows, route, dict(config, updates=4))
            receipt = schedule_receipt(rows, route, inputs)
            assert max(receipt["history_lengths"][2]) == 29
            assert len({i for batch in inputs for i in batch}) == 91 * config["batch"]
            a = example(config, rows, inputs, root / f"{method}-detailed", True)
            b = example(config, rows, inputs, root / f"{method}-benchmark", False)
            for key in ("actor", "forward_kl", "gold_ntp", "total_loss", "gradient_norm_preclip",
                        "training_row_indices", "exact", "valid", "duplicates", "lr"):
                assert [record[key] for record in a[3]] == [record[key] for record in b[3]], key
            assert [record["step"] for record in b[3]] == [1, 2, 3, 4]
            assert [record["phase"] for record in b[3]] == ["warmup", "measure", "measure", "measure"]
            for left, right in zip(a[0].values(), b[0].values(), strict=True):
                assert torch.equal(left, right)
            assert a[1]["param_groups"] == b[1]["param_groups"]
            for key, fields in a[1]["state"].items():
                assert all(torch.equal(value, b[1]["state"][key][field]) for field, value in fields.items())
            assert torch.equal(a[2], b[2])
            assert (root / f"{method}-detailed" / "candidates.jsonl").is_file()
            assert not (root / f"{method}-benchmark" / "candidates.jsonl").exists()
            results.append({"method": method, "optimizer_updates_each": 4, "exact_loss_gradient_parameter_adam_rng": True,
                            "historical_first_two_and_prefix_stable": True, "schedule_sha256": receipt["row_identities_sha256"]})
    print(json.dumps({"device": "cpu", "torch": torch.__version__, "compile_shutdown_failure_propagation": True,
                      "results": results}))


if __name__ == "__main__":
    main()
