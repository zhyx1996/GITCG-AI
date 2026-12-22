"""Sample only expert decisions from the training split for the PPO auxiliary loss."""
import json
import random
import torch
from torch.nn import functional as F
from .scale_cache import CACHE, DATA
from bridge import require


class ExpertBatches:
    def __init__(self, catalog, weight):
        self.cards = catalog.features.cuda()
        self.weight = weight
        games = json.loads((DATA/"games.json").read_text())["games"]
        require(len(games)==5000 and all(g["split"]=="train" for g in games[:4000]),
                "invalid BC split")

    def reset(self, seed):
        self.rng = random.Random(seed)
        self.queue = []

    def __call__(self, model):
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
