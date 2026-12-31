"""Sample only expert decisions from the training split for the PPO auxiliary loss."""
import json
import random
import zlib
import torch
from torch.nn import functional as F
from .scale_cache import CACHE, DATA
from bridge import require


def action_nll(scores, plans, valid, targets):
    """Supervise a base action, marginalizing its latent payment, in log space."""
    selected = valid & (plans[..., 0] == targets[:, None])
    logits = scores.float().masked_fill(~valid, -torch.inf)
    matched = logits.masked_fill(~selected, -torch.inf)
    return (logits.logsumexp(-1) - matched.logsumexp(-1)).mean()


def with_payments(row):
    """Preserve free preparation choices and their independent reroll features."""
    from .payments import generic_options
    if row["phase"] == "action":
        return dict(row, pay31=generic_options(row), payment_version=32)
    require(row["phase"] in ("mulligan", "choose_active", "forced_switch", "roll", "choice")
            and "pay31" not in row, "unexpected imitation phase")
    return row


def marginal_imitation(model, group, catalog):
    """Use the deployed V3.2+ payment path without teaching default dice."""
    from .v2_ppo_train import expand
    device = next(model.parameters()).device
    rows = [with_payments(row) for row in group]
    for row in rows:
        require(type(row["chosen"]) is int and 0 <= row["chosen"] < len(row["legal_actions"]),
                "invalid imitation label")
    inputs = expand(model.batch_inputs(rows, catalog, indexed=True), catalog, device)
    targets = torch.tensor([row["chosen"] for row in rows], device=device)
    scores = model(**inputs)[0]
    loss = (action_nll(scores, inputs["pay_data"], inputs["pay_keep"], targets)
            if "pay_data" in inputs else F.cross_entropy(scores.float(), targets))
    if not torch.isfinite(loss):
        raise FloatingPointError("invalid marginal imitation loss")
    return loss


class ExpertBatches:
    def __init__(self, catalog, weight):
        self.catalog = catalog
        self.cards = catalog.features.cuda()
        self.weight = weight
        self.mcp_rows = []
        self.mcp_count = 0
        self.human_count = 0
        self.human_rows = []
        self.marginal_payments = False
        games = json.loads((DATA/"games.json").read_text())["games"]
        require(len(games)==5000 and all(g["split"]=="train" for g in games[:4000]),
                "invalid BC split")

    def reset(self, seed):
        self.rng = random.Random(seed)
        self.queue = []

    def sample_rows(self):
        needed = 28 if self.mcp_rows else 32
        if len(self.queue) < needed:
            while len(self.queue) < needed:
                path = DATA/f"{self.rng.randrange(4000)}.z"
                rows = json.loads(zlib.decompress(path.read_bytes()))
                self.queue.extend(row for row in rows if row["teacher_agent"] == "expert")
            self.rng.shuffle(self.queue)
        group, self.queue = self.queue[:needed], self.queue[needed:]
        if self.mcp_rows:
            n = getattr(self, "human_slots", 1) if getattr(self, "human_rows", None) else 0
            if n:
                # Keep old one-slot runs reproducible, avoid duplicate human
                # decisions within a batch when enough examples exist.
                if n == 1:
                    group.append(self.rng.choice(self.human_rows))
                elif len(self.human_rows) >= n:
                    group.extend(self.rng.sample(self.human_rows, n))
                else:
                    group.extend(self.rng.choices(self.human_rows, k=n))
                self.human_count += n
            group.extend(self.rng.choices(self.mcp_rows, k=4-n))
            self.mcp_count += 4-n
        return group

    def __call__(self, model):
        if hasattr(model, "batch_inputs"):
            group = self.sample_rows()
            if self.marginal_payments:
                return marginal_imitation(model, group, self.catalog)
            inputs = model.batch_inputs(group, self.catalog)
            targets = torch.tensor([row["chosen"] for row in group], device="cuda")
            return F.cross_entropy(model(**{key:value.cuda() for key,value in inputs.items()})[0], targets)
        if not self.queue:
            path = CACHE/f"{self.rng.randrange(200)}.pt"
            self.queue = torch.load(path, map_location="cpu",weights_only=True)
            self.rng.shuffle(self.queue)
        features, labels = self.queue.pop()
        ids = [i for i,r in enumerate(labels) if r["teacher_agent"]=="expert"]
        if not ids:
            return self(model)
        x = {k:v[ids].cuda() for k,v in features.items()}
        for name in ("entity_card","move_card","hist_cards","opp_card"):
            x[name] = self.cards[x[name].squeeze(-1).long()]
        targets = torch.tensor([labels[i]["chosen"] for i in ids],device="cuda")
        return F.cross_entropy(model(**x)[0],targets)
