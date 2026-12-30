"""Short V3.3 dice imitation. No changes to sampling or PPO likelihoods."""
import json
import random
import zlib
import torch
from bridge import ELEMENTS


def demo(row):
    moves = row["legal_actions"]
    if row["phase"] == "roll" and len(moves) > 1:
        keep = {8} | {e["card_id"] // 100 % 10 for e in row["entities"]
                      if e["kind"] == "character" and e["side"] == "self" and e["features"]["alive"]}
        for i, move in enumerate(moves):
            if all(not (move["features"]["payment_"+f] if j in keep else move["retained"][j-1])
                   for j, f in enumerate(ELEMENTS, 1)):
                return dict(row, chosen=i)
    if row["phase"] == "action":
        base = row["chosen"]
        group = [p for p in row["pay31"] if p[0] == base]
        if len(group) > 1:
            auto = [moves[base]["features"]["payment_"+f] for f in ELEMENTS]
            if any(p[2][:8] == auto for p in group):
                return dict(row, pay31=group, chosen=next(i for i,p in enumerate(group) if p[2][:8] == auto))


def load(parent, humans):
    rolls, payments = [], []
    for folder in sorted(parent.glob("batch-??")):
        for path in random.Random(folder.name).sample(sorted(folder.glob("*.json.z")), 8):
            for row in json.loads(zlib.decompress(path.read_bytes()))["actions"]:
                item = demo(row)
                if item:
                    (rolls if row["phase"] == "roll" else payments).append(item)
    personal = [r for r in humans if r["phase"] == "roll"]
    if not rolls or not payments or not personal:
        raise ValueError("missing dice demonstrations")
    print("dice warmup: human rolls / team rolls / auto payments",len(personal),len(rolls),len(payments))
    return personal, rolls, payments


def loss(model, catalog, data, rng):
    from .v2_ppo_train import expand
    personal, rolls, payments = data
    group = [rng.choice(personal), rng.choice(rolls), *rng.choices(payments,k=2)]
    device = next(model.parameters()).device
    inputs = expand(model.batch_inputs(group,catalog,indexed=True),catalog,device)
    scores = model(**inputs)[0].float()
    return torch.nn.functional.cross_entropy(scores,torch.tensor([r["chosen"] for r in group],device=device))
