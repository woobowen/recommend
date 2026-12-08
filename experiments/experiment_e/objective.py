"""Position-support probabilities and Experiment E loss terms."""

import torch


def log_distributions(logits):
    return tuple(values.float().log_softmax(dim=-1) for values in logits)


def reward_and_advantage(candidates, target, catalog):
    tuples = [tuple(sid) for sid in candidates.detach().cpu().tolist()]
    valid = torch.tensor([sid in catalog for sid in tuples], device=candidates.device)
    exact = candidates.eq(target).all(dim=-1)
    reward = (valid & exact).float()
    return reward, reward - reward.mean(), valid


def candidate_and_reference(current, reference, selected, old, advantage, epsilon):
    chosen = torch.stack([
        logp.gather(1, indices[:, None]).squeeze(1)
        for logp, indices in zip(current, selected)
    ], dim=1)
    ratio = (chosen - old.detach()).exp()
    advantage = advantage.detach()[:, None]
    raw = ratio * advantage
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon) * advantage
    actor = -torch.minimum(raw, clipped).sum()
    kl = sum(
        (logp.exp() * (logp - ref.detach())).sum()
        for logp, ref in zip(current, reference)
    )
    return actor, kl, ratio.detach()


@torch.no_grad()
def sample(route, row, group_size, generator):
    support = route.supports
    ids = support[0].new_empty((group_size, 0))
    old = []
    for position, actions in enumerate(support):
        logp = route.action_logits(row, ids)[position].float().log_softmax(-1)
        selected = torch.multinomial(logp.exp(), 1, replacement=True, generator=generator)
        old.append(logp.gather(1, selected))
        ids = torch.cat((ids, actions[selected]), dim=1)
    return ids, torch.cat(old, dim=1)


def action_indices(candidates, supports):
    result = []
    for position, support in enumerate(supports):
        matches = candidates[:, position, None].eq(support)
        if not bool(matches.sum(dim=1).eq(1).all()):
            raise ValueError(f"invalid or ambiguous sampled action at position {position + 1}")
        result.append(matches.long().argmax(dim=1))
    return tuple(result)
