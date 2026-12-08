"""Exercise the actual route's prefix reuse, replay, and duplicate backward on CPU."""
import io
from pathlib import Path
import sys
import types

import torch

# Input is the exact E llama_route.py source. Its fixed dependencies come from
# an already deployed E package visible through PYTHONPATH.
bound_source = Path(sys.argv[1])
module = types.ModuleType("experiment_e.llama_width_fixture_target")
module.__file__ = str(bound_source)
module.__package__ = "experiment_e"
sys.modules[module.__name__] = module
exec(compile(sys.stdin.read(), str(bound_source), "exec"), module.__dict__)
route = module.Route.__new__(module.Route)
route.device = torch.device("cpu")
route.supports = tuple(torch.arange(5) + 10 * i for i in range(4))
scale = torch.nn.Parameter(torch.tensor([-.2, -.1, 0., .1, .2]))
calls = []


def decode(ids, past):
    assert ids.shape == (1, 1)
    prefix = past + (int(ids[0, 0]),)
    calls.append(prefix)
    return prefix, prefix


route._prefill = lambda row: ((), ())
route._actor_decode = decode
route._logits = lambda prefix, pos: (scale * (1 + pos + sum(prefix) / 23))[None, :]
ids, old = route.sample(None, 20, torch.Generator().manual_seed(42))
assert ids.shape == old.shape == (20, 4) and not old.requires_grad
pos_unique = [len({tuple(row[:p]) for row in ids.tolist()}) for p in range(1, 4)]
assert len(calls) == sum(pos_unique)
assert len(calls) == len(set(calls))
recomputed = torch.cat([
    torch.stack([
        logit.log_softmax(-1).gather(1, (chunk[:, pos] - pos * 10)[:, None])[:, 0]
        for pos, logit in enumerate(route.action_logits(None, chunk))], dim=1)
    for chunk in ids.split(5)
])
assert torch.equal(old, recomputed.detach())
example = torch.tensor([[0, 10, 20], [0, 10, 20], [1, 11, 21]])
solo = route.action_logits(None, example[:1])
multi = route.action_logits(None, example)
assert all(torch.equal(x[0], y[0]) and torch.equal(y[0], y[1])
           for x, y in zip(solo, multi, strict=True))
solo_gradient, = torch.autograd.grad(solo[-1][0, 4], scale)
joined_gradient, = torch.autograd.grad(multi[-1][:2, 4].sum(), scale)
assert torch.equal(2 * solo_gradient, joined_gradient) and torch.any(joined_gradient != 0)
print("PASS_CPU_SYNTHETIC_WIDTH1 candidate_counts=20; old/current equal; "
      f"visited_distinct_prefix_counts={pos_unique}; "
      "identical-prefix branch computed once with duplicate gradient multiplicity=2")
