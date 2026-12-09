"""CPU check for A0 beam replay and optional archived validation records."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from .config import CONDITIONS
from .llama_route import Route, evaluate_checkpoint, native


def logits(position, prefix, actions):
    state = sum((i + 1) * token for i, token in enumerate(prefix))
    return [math.sin((position + 1) * (token + state) * 0.17) for token in actions]


class Fixture(Route):
    def __init__(self):
        self.supports = tuple(torch.arange(100 * i, 100 * i + size)
                              for i, size in enumerate((27, 42, 30, 31)))
        self.decoded = []

    def _prefill(self, row):
        return (), ()

    def _logits(self, prefix, position):
        return torch.tensor([logits(position, prefix, self.supports[position].tolist())], dtype=torch.float64)

    def _next_actions(self, prefixes, parents, position):
        assert all(parents[prefix[:-1]] + (prefix[-1],) == prefix for prefix in prefixes)
        self.decoded.extend(prefixes)
        return torch.cat([self._logits(prefix, position) for prefix in prefixes]), {p: p for p in prefixes}


def exhaustive_steps(supports, width):
    active = [((), ())]
    for position, actions in enumerate(supports):
        expanded = []
        for prefix, path in active:
            values = logits(position, prefix, actions.tolist())
            norm = math.log(math.fsum(math.exp(value) for value in values))
            expanded.extend((prefix + (token,), path + (value - norm,))
                            for token, value in zip(actions.tolist(), values, strict=True))
        active = sorted(expanded, key=lambda row: sum(row[1]), reverse=True)[:width]
    return active


def check_beam():
    route = Fixture()
    observed, scores = route.beam(None, 20)
    expected = exhaustive_steps(route.supports, 20)
    assert observed.tolist() == [list(prefix) for prefix, _ in expected]
    torch.testing.assert_close(scores, torch.tensor([path for _, path in expected], dtype=scores.dtype),
                               atol=1e-13, rtol=0)
    continuation_decodes = len(route.decoded)
    assert continuation_decodes == 60
    assert [len(set(prefix for prefix in route.decoded if len(prefix) == level))
            for level in (1, 2, 3)] == [20, 20, 20]
    fresh = route.action_logits(None, observed)
    replayed = torch.stack([
        dist.log_softmax(-1).gather(1, observed[:, pos, None] - actions[0]).squeeze(1)
        for pos, (dist, actions) in enumerate(zip(fresh, route.supports, strict=True))
    ], dim=1)
    torch.testing.assert_close(scores, replayed, atol=1e-13, rtol=0)
    print(json.dumps({"scope": "synthetic CPU policy; no A0 model loaded", "candidates": 20,
                      "logp_shape": list(scores.shape), "continuation_decodes": continuation_decodes,
                      "independent_beam_and_conditional_logp_match": True,
                      "fresh_action_replay_max_abs_logp_error": float((scores - replayed).abs().max())}))


def check_archive(source):
    summary = json.loads((source / "summary.json").read_text())

    def archive(_config, _state, split, conditions, limit, output):
        assert split == "validation" and conditions == CONDITIONS and limit == 4
        for condition in conditions:
            (output / condition).mkdir()
            shutil.copyfile(source / condition / "predictions.jsonl", output / condition / "predictions.jsonl")
        return summary

    with TemporaryDirectory(prefix="ipa-llama-archived-cpu-check-") as temporary:
        output = Path(temporary)
        with patch.object(native, "evaluate_checkpoint", archive):
            assert evaluate_checkpoint({}, {}, "validation", CONDITIONS, 4, output) == summary
        receipt = json.loads((output / "ipa_validation_axis.json").read_text())
    raw_hashes = {condition: hashlib.sha256((source / condition / "predictions.jsonl").read_bytes()).hexdigest()
                  for condition in CONDITIONS}
    print(json.dumps({"scope": "E archived raw predictions; no new generation", "source": str(source.resolve()),
                      "raw_prediction_sha256": raw_hashes, **receipt}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-evaluation", type=Path)
    args = parser.parse_args()
    check_beam()
    if args.archived_evaluation is not None:
        check_archive(args.archived_evaluation)


if __name__ == "__main__":
    main()
