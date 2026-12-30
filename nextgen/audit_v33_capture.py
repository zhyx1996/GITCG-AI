"""CPU check of private local GCG recordings. Print aggregate counts only."""
from collections import Counter
from pathlib import Path
import sys

import torch
from arena.gcg_candidates import rows
from bridge import require
from .catalog import Catalog
from .v33 import hand_batch
from .v2_ppo_train import expand


def check(path, catalog):
    records = list(rows(path.read_text("utf8").splitlines()))
    counts = Counter(states=len(records))
    require(bool(records), "no board states")
    for start in range(0, len(records), 12):
        group = records[start:start+12]
        direct = hand_batch(group, catalog, state_only=True)
        indexed = expand(hand_batch(group, catalog, state_only=True, indexed=True), catalog, "cpu")
        require(direct.keys() == indexed.keys(), "different inputs")
        for key in direct:
            require(torch.equal(direct[key], indexed[key]), "encoding mismatch " + key)
        for i, row in enumerate(group):
            quotes = row["_capture_meta"].get("visible_quotes", [])
            counts["quoted"] += bool(quotes)
            refs = {e["ref"]: j for j, e in enumerate(row["entities"],1)}
            for owner, cost in quotes:
                if isinstance(owner, int):
                    counts["skill"] += 1
                    positions = (direct["skill_info"][i,:,25] == 1) & (direct["skill_info"][i,:,24] == 0)
                    require(any(torch.equal(direct["skill_card"][i,j],catalog.lookup(owner))
                                and direct["skill_info"][i,j,:12].tolist() == cost
                                for j in positions.nonzero().flatten()), "skill price mismatch")
                    continue
                hand = owner.startswith("self/hand_card/")
                counts["hand" if hand else "switch"] += 1
                if hand and not any(a.get("source")==owner and a["verb"]=="play_card"
                                    for a in row["legal_actions"]):
                    counts["no_play"] += 1
                vec = direct["card_extra"][i, refs[owner]]
                require(vec[:12].tolist() == cost and vec[12:14].tolist() == [1,0],
                        "price or availability mismatch")
    return counts


if __name__ == "__main__":
    torch.set_num_threads(2)
    catalog = Catalog(rules="v7.3.0")
    from .v33_catalog import extend
    extend(catalog, None)
    for filename in sys.argv[1:]:
        print(Path(filename).name, check(Path(filename), catalog))
