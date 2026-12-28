"""Sampling from padded legal lists. Top-k and top-fraction precede nucleus filtering."""
import math
import torch


def distribution(logits, legal, *, temperature=1., top_k=None, fraction=None, top_p=1.):
    if logits.ndim != 2 or logits.shape != legal.shape or legal.dtype != torch.bool:
        raise ValueError("expected logits and boolean mask [batch, candidates]")
    if not legal.any(-1).all() or not torch.isfinite(logits[legal]).all():
        raise ValueError("empty legal set or nonfinite legal score")
    if not (math.isfinite(temperature) and temperature > 0 and 0 < top_p <= 1):
        raise ValueError("invalid temperature or top_p")
    scores = logits.float().masked_fill(~legal, -torch.inf)
    ordered, indices = torch.sort(scores, descending=True, stable=True)
    ranks = torch.arange(scores.shape[1], device=logits.device)
    count = legal.sum(-1, keepdim=True)
    if fraction is not None:
        if not 0 < fraction <= 1:
            raise ValueError("fraction must be in (0,1]")
        count = (count * fraction).ceil().long()
    if top_k is not None:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be positive")
        count = count.clamp_max(top_k)
    ordered = (ordered - ordered[:, :1]) / temperature
    ordered = ordered.masked_fill(ranks >= count, -torch.inf)
    if top_p < 1:
        cumulative = ordered.softmax(-1).cumsum(-1)
        # Include the first action crossing p, even when that is the only action.
        previous = torch.nn.functional.pad(cumulative[:, :-1], (1, 0))
        ordered = ordered.masked_fill(previous >= top_p, -torch.inf)
    return torch.zeros_like(scores).scatter(1, indices, ordered.softmax(-1))


def payment_distribution(logits, legal, bases, action_mask, top_p):
    """Truncate whole actions by marginal probability, preserving conditional payments."""
    joint = logits.float().masked_fill(~legal, -torch.inf).softmax(-1)
    if top_p == 1:
        return joint
    mass = joint.new_zeros(action_mask.shape).scatter_add_(1,bases,joint)
    marginal = distribution(mass.clamp_min(torch.finfo(mass.dtype).tiny).log(),
                            action_mask,top_p=top_p)
    keep = marginal.gather(1,bases) > 0
    filtered = joint * keep
    return filtered / filtered.sum(-1,keepdim=True)


def choose(logits, legal, *, greedy=False, generator=None, **options):
    p = distribution(logits, legal, **options)
    idx = p.argmax(-1) if greedy else torch.multinomial(p, 1, generator=generator).squeeze(-1)
    return idx, p
