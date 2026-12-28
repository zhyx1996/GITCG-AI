"""Visible-only payment alternatives and end-phase potential for Piovium 7.3."""
from functools import lru_cache
import math
from bridge import ELEMENTS, require

LIBEN, VANARANA, HALL = 322008, 321011, 321042
# Paid, remaining, stored by Vanarana, Liben dice/completions, collectibles,
# affordable skill/card counts, number of distinct remaining elements.
PAY_WIDTH = 30
COLLECTORS = {f"card/{key}":key for key in (LIBEN,VANARANA,HALL)}


@lru_cache(maxsize=8192)
def combinations(stock, fixed, amount, aligned, any_cost):
    """Enumerate bounded multisets, never permutations of identical dice."""
    needed = amount + aligned + any_cost
    out = []

    def visit(i, left, paid):
        if not left:
            p = paid + (0,) * (8-i)
            omni = p[7] - max(0, amount - p[fixed-1])
            if omni < 0:
                return
            if aligned and omni + max(p[j] - (min(amount, p[j]) if j+1 == fixed else 0)
                                      for j in range(7)) < aligned:
                return
            out.append(p)
        elif i < 8 and left <= sum(stock[i:]):
            for n in range(min(left, stock[i])+1):
                visit(i+1, left-n, paid+(n,))

    visit(0, needed, ())
    return tuple(out)


def recovery(stock, supports):
    """If ending now, without further effects. Each die is consumed at most once."""
    pool = list(stock)
    stored = [0]*8
    collected = completed = items = 0
    for card, progress in supports:
        if card not in (LIBEN, VANARANA, HALL):
            continue
        # Piovium absorbDice sorts ascending by (isOmni, -count, diceIndex).
        order = sorted(range(8), key=lambda i: (i == 7, -pool[i], 9 if i == 4 else i))
        limit = max(0, 3-progress) if card == LIBEN else 2
        used = 0
        for i in order:
            n = min(pool[i], limit-used, 1 if card == LIBEN and i != 7 else 2)
            if not n:
                continue
            pool[i] -= n
            used += n
            if card == VANARANA:
                stored[i] += n
        if card == LIBEN:
            collected += used
            completed += int(progress+used >= 3)
        elif card == HALL:
            items += used
    return stored + [collected, completed, items]


def legal_payments(stock, action, price):
    choices = combinations(stock, *price)
    if action["verb"] == "tune" and not action.get("allow_tuning_any_dice"):
        choices = tuple(p for p in choices if not p[7] and not p[ELEMENTS.index(action["element"])])
    require(choices, "no valid payment for legal action")
    return choices


def remaining(stock, paid, action):
    left = tuple(x-y for x,y in zip(stock,paid))
    if action["verb"] == "tune":
        return tuple(x+int(face==action["element"]) for x,face in zip(left,ELEMENTS))
    return left


def price_of(action):
    f = action["features"]
    fixed = ELEMENTS.index(action["element"])+1 if f["elemental_cost"] else 0
    return fixed, f["elemental_cost"], f["same_cost"], f["any_cost"]


def generic_options(row):
    """V3.2 uses legal costs only. No definition IDs or suggested dice."""
    team = next(e["features"] for e in row["entities"] if e["ref"] == "self")
    stock = tuple(team["dice_"+face] for face in ELEMENTS)
    result = []
    for index, move in enumerate(row["legal_actions"]):
        choices = legal_payments(stock, move, price_of(move))
        for paid in choices:
            dice = [i for i,n in enumerate(paid,1) for _ in range(n)]
            left = remaining(stock, paid, move)
            result.append((index, dice, list(paid+left), -math.log(len(choices))))
    return result


def payment_options(row):
    """Return flat (base action, exact payment, features, log prior) records."""
    team = next(e["features"] for e in row["entities"] if e["ref"] == "self")
    stock = tuple(team["dice_"+face] for face in ELEMENTS)
    progress = {r["owner"]: r["value"] for r in row.get("resources", ())
                if r["name"] == "collected"}
    supports = [(e["card_id"], progress.get(e["ref"], 0)) for e in row["entities"]
                if e["kind"] == "support" and e["side"] == "self"]
    moves = row["legal_actions"]
    prices = [price_of(a) for a in moves]

    # Static affordability of current quotes only, not a simulation of the next state.
    @lru_cache(maxsize=256)
    def resources(left, collectors, played):
        affordable = [set(), set()]
        for a, price in zip(moves, prices):
            if played and a.get("source") == played:
                continue
            if a["verb"] in ("use_skill", "play_card") and combinations(left, *price):
                affordable[int(a["verb"] == "play_card")].add((a.get("source"),a.get("action_id")))
        return recovery(left, collectors) + [len(s) for s in affordable] + [sum(v>0 for v in left[:7])]

    result = []
    for index, (a, price) in enumerate(zip(moves, prices)):
        f = a["features"]
        auto = tuple(f["payment_"+face] for face in ELEMENTS)
        choices = legal_payments(stock, a, price)
        played = a.get("source") if a["verb"] in ("play_card","tune") else None
        collectors = list(supports)
        if a["verb"] == "play_card":
            target = a.get("target","")
            if target.startswith("self/support/"):
                # Only project removal when replacing a support at capacity.
                if len(collectors) == 4 and a.get("action_id") in COLLECTORS:
                    collectors.pop(int(target.rsplit("/",1)[1]))
            if len(collectors)<4 and a.get("action_id") in COLLECTORS:
                collectors.append((COLLECTORS[a["action_id"]],0))
        require(auto in choices, "engine payment absent from legal multisets")
        for paid in (auto, *(p for p in choices if p != auto)):
            left = remaining(stock, paid, a)
            dice = [i for i,n in enumerate(paid,1) for _ in range(n)]
            # Keep 90% of the initial mass on the incumbent heuristic during migration.
            prior = 1 if len(choices)==1 else (.9 if paid==auto else .1/(len(choices)-1))
            result.append((index, dice, list(paid+left)+resources(left,tuple(collectors),played), math.log(prior)))
    return result
