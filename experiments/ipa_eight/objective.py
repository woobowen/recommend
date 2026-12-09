"""Four-token IPA rewards and the candidate-prefix policy objective."""

import torch

from experiments.experiment_e.objective import action_indices, log_distributions, sample


from .config import METHODS


U = (0.25, 0.25, 0.25, 0.25)
F = (0.40, 0.30, 0.20, 0.10)


@torch.no_grad()
def credit(candidates, target, catalog, method):
    """Use the complete, multiplicity-preserving group for all centering."""
    if candidates.ndim != 2 or candidates.shape[1] != 4 or target.shape != (4,):
        raise ValueError("expected candidates [G,4] and target [4]")
    if tuple(target.tolist()) not in catalog:
        raise ValueError("training target is absent from the bound SID catalog")
    valid = torch.tensor([tuple(sid) in catalog for sid in candidates.tolist()],
                         device=candidates.device, dtype=torch.bool)
    matches = candidates.eq(target)
    exact = matches.all(dim=-1)
    matched = matches.cumprod(dim=-1) if method.prefix else matches
    weights = torch.tensor(F if method.front_weighted else U, device=candidates.device)
    components = matched * valid[:, None] * weights
    rewards = components.sum(dim=1)
    if method.local:
        coefficients = 4 * (components - components.mean(dim=0))
    else:
        coefficients = (rewards - rewards.mean())[:, None].expand_as(components)
    return rewards, coefficients, valid, exact


def candidate_terms(current, reference, selected, old, coefficients, epsilon):
    """Return unnormalized actor and forward KL sums for one candidate chunk."""
    chosen = torch.stack([dist.gather(1, action[:, None]).squeeze(1)
                          for dist, action in zip(current, selected, strict=True)], dim=1)
    if chosen.shape != old.shape or chosen.shape != coefficients.shape:
        raise ValueError("old and coefficients must match the selected [chunk,4] scores")
    ratio = (chosen - old.detach()).exp()
    coefficients = coefficients.detach()
    actor = -torch.minimum(ratio * coefficients,
                           ratio.clamp(1 - epsilon, 1 + epsilon) * coefficients).sum()
    kl = sum((dist.exp() * (dist - fixed.detach())).sum()
             for dist, fixed in zip(current, reference, strict=True))
    return actor, kl, ratio.detach()


def beam_step(prefixes, paths, logp, support, width):
    """Expand using cumulative log scores, retaining each token's conditional score."""
    totals = paths.sum(dim=1, keepdim=True) + logp
    # Stable ties follow the previous beam order, then the position support order.
    keep = totals.flatten().argsort(descending=True, stable=True)[:width]
    parents = keep // support.numel()
    actions = keep % support.numel()
    return (torch.cat((prefixes[parents], support[actions, None]), dim=1),
            torch.cat((paths[parents], logp[parents, actions, None]), dim=1))


@torch.no_grad()
def beam(route, row, width):
    prefixes = route.supports[0].new_empty((1, 0))
    paths = torch.empty((1, 0), device=prefixes.device)
    next_logits = route.rollout_step(row) if hasattr(route, "rollout_step") else None
    for position, support in enumerate(route.supports):
        logits = next_logits(prefixes) if next_logits else route.action_logits(row, prefixes)[position]
        logp = logits.float().log_softmax(dim=-1)
        prefixes, paths = beam_step(prefixes, paths, logp, support, width)
    return prefixes, paths


def rollout(route, row, group, generator, method):
    if method.beam:
        return route.beam(row, group) if hasattr(route, "beam") else beam(route, row, group)
    return (route.sample(row, group, generator) if hasattr(route, "sample")
            else sample(route, row, group, generator))
