"""Score a reconstructed player view without counting payments as extra actions."""
import math
import torch

from bridge import ELEMENTS
from nextgen.payments import legal_payments, price_of, remaining


def joint_row(row):
    """Keep the original observation for archive matching. Merge only tune variants."""
    team = next(e["features"] for e in row["entities"] if e["ref"] == "self")
    stock = tuple(team["dice_"+face] for face in ELEMENTS)
    if sum(stock) != team["dice_count"] or any(n < 0 for n in stock):
        raise ValueError("incomplete dice")
    moves, plans, tunes = [], [], {}
    for move in row["legal_actions"]:
        if move["verb"] == "tune":
            key = (move["source"], move["element"])
            paid = tuple(move["features"]["payment_"+f] for f in ELEMENTS)
            if key in tunes:
                tunes[key].add(paid)
                continue
            tunes[key] = {paid}
        moves.append(move)
    for i, move in enumerate(moves):
        choices = legal_payments(stock, move, price_of(move))
        if move["verb"] == "tune":
            allowed = tunes[move["source"], move["element"]]
            choices = [p for p in choices if p in allowed]
            if not choices or len(choices) != len(allowed):
                raise ValueError("invalid tune payment")
        prior = -math.log(len(choices))
        for paid in choices:
            dice = [k for k, count in enumerate(paid, 1) for _ in range(count)]
            plans.append((i, dice, list(paid + remaining(stock, paid, move)), prior))
    return dict(row, legal_actions=moves, pay31=plans, payment_version=32)


@torch.inference_mode()
def score_actions(row, engine):
    """Return one score and one preferred legal payment per distinct action."""
    joint = row.get("phase") == "action" and getattr(engine, "payment_version", 0) == 32
    view = joint_row(row) if joint else row
    inputs = engine.policy.batch_inputs([view], engine.catalog)
    output = engine.policy(**{k: v.to(engine.device) for k, v in inputs.items()})
    actions = view["legal_actions"]
    scores = output[0][0].float().cpu()
    value = output[1][0] if len(output) > 1 and output[1] is not None else None
    if not joint:
        return actions, scores[:len(actions)], value
    plans = view["pay31"]
    if scores.numel() != len(plans):
        raise ValueError("payment score mismatch")
    # Each score already includes -log(number of payments for that action).
    # Sum probability mass before ranking, then pick the best conditional payment.
    sizes = [0] * len(actions)
    for base, *_ in plans:
        sizes[base] += 1
    priced, marginal = [], []
    offset = 0
    for action, group in zip(actions, scores.split(sizes), strict=True):
        paid = plans[offset + int(group.argmax())][2][:8]
        f = dict(action["features"])
        f.update({"payment_"+face:n for face,n in zip(ELEMENTS, paid, strict=True)})
        priced.append(dict(action, features=f))
        marginal.append(group.logsumexp(0))
        offset += len(group)
    return priced, torch.stack(marginal), value
