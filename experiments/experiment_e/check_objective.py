"""Analytic CPU regression for Experiment E, independent of either model."""

import json
import math

import torch

from objective import action_indices, candidate_and_reference, log_distributions
from objective import reward_and_advantage, sample


def main():
    support = tuple(torch.tensor([10 * j, 10 * j + 1, 10 * j + 2]) for j in range(4))
    target = torch.tensor([0, 10, 20, 30])
    miss = torch.tensor([1, 11, 21, 31])
    missing = torch.tensor([2, 10, 21, 32])
    candidates = torch.stack([target, miss, miss, missing])
    reward, advantage, valid = reward_and_advantage(
        candidates, target, {tuple(target.tolist()), tuple(miss.tolist())})
    assert reward.tolist() == [1., 0., 0., 0.]
    assert advantage.tolist() == [.75, -.25, -.25, -.25]
    assert valid.tolist() == [True, True, True, False]
    for row, expected in ((target, 1), (miss, 0)):
        r, a, _ = reward_and_advantage(row.repeat(3, 1), target, {tuple(row.tolist())})
        assert r.tolist() == [expected] * 3 and not bool(a.any())
    indices = action_indices(candidates, support)
    logits = [torch.zeros(4, 3, requires_grad=True) for _ in range(4)]
    current = log_distributions(logits)
    old = torch.full((4, 4), -math.log(3), requires_grad=True)
    reference = tuple(values.detach().requires_grad_(True) for values in current)
    actor, kl, ratio = candidate_and_reference(current, reference, indices, old, advantage, .2)
    assert torch.allclose(ratio, torch.ones_like(ratio))
    assert actor.item() == 0.0 and kl.item() == 0.0
    actor_grads = torch.autograd.grad(actor, logits, retain_graph=True)
    for grad, selected in zip(actor_grads, indices):
        expected = advantage[:, None] * (
            torch.full((4, 3), 1 / 3.) - torch.nn.functional.one_hot(selected, 3))
        torch.testing.assert_close(grad, expected)
    detached_grads = torch.autograd.grad(actor + kl, (old, *reference), allow_unused=True)
    assert all(grad is None for grad in detached_grads)
    redistributed = [torch.tensor([1 / 3, .6, 1 / 15]).log()[None, :].expand(4, -1)
                     for _ in range(4)]
    _, full_kl, _ = candidate_and_reference(
        current, redistributed, indices, old, advantage, .2)
    expected = sum(math.log((1 / 3) / p) / 3 for p in (1 / 3, .6, 1 / 15))
    torch.testing.assert_close(full_kl / 16, torch.tensor(expected))

    old_shifted = old.detach().clone()
    old_shifted[0] -= math.log(2)
    old_shifted[1] += math.log(2)
    clipped, _, _ = candidate_and_reference(current, reference, indices, old_shifted, advantage, .2)
    terms = torch.tensor([1.2 * .75, .8 * (-.25), -.25, -.25])
    torch.testing.assert_close(clipped, -4 * terms.sum())

    class ToyRoute:
        supports = support

        @staticmethod
        def action_logits(row, ids):
            # Candidate prefixes select the next dominant action.
            values = [torch.zeros(len(ids), 3)]
            for pos in range(ids.shape[1]):
                values.append(torch.nn.functional.one_hot(ids[:, pos] % 10, 3).float() * 60)
            return values

    picked, sampled_old = sample(ToyRoute(), None, 30, torch.Generator().manual_seed(42))
    assert torch.equal((picked % 10), (picked[:, :1] % 10).expand_as(picked))
    assert set(picked[:, 0].tolist()) == {0, 1, 2} and picked.shape == (30, 4)
    assert torch.allclose(sampled_old[:, 0], torch.full((30,), -math.log(3)))
    print(json.dumps({"mixed_reward": reward.tolist(), "advantage": advantage.tolist(),
                      "ratio": ratio.tolist(), "actor": actor.item(),
                      "actor_gradient_norms": [float(grad.norm()) for grad in actor_grads],
                      "full_kl_per_token": float(full_kl.detach() / 16),
                      "clipped_actor_sum": float(clipped.detach()), "sampled_candidates": len(picked)}))


if __name__ == "__main__":
    main()
