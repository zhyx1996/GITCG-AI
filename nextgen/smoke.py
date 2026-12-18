"""One disposable update, whole-game evaluations, one policy match. CPU only."""
from collections import Counter, deque
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import time

import torch
from gitcg import ActionResponse, CreateParam, Deck, Game, GameStatus, low_level
from baseline.baseline import Baseline, CHARACTERS, CARDS, ENGINE, PROTOCOL, player_view, proto_dict
from bridge import require, response_for
from .catalog import Catalog, RULES, ENCODER
from .features import WINDOW, batch, fixture, from_game, memory_event, observe, split_games
from .policy import Config, Policy, losses
from .sampling import choose
from .history import public_events, LIMIT

HELD = 332004
OUT = Path(__file__).resolve().parents[1] / "runs" / "nextgen"


class Agent(Baseline):
    def __init__(self, seat, errors, model, catalog, generator):
        super().__init__(seat, None, errors)
        self.public = deque(maxlen=LIMIT)
        self.history = deque(maxlen=WINDOW)
        self.model, self.catalog, self.rng = model, catalog, generator
        self.played = Counter()

    def on_notify(self, notification):
        super().on_notify(notification)
        self.public.extend(public_events(notification, self.seat))

    def record(self, kind, chosen, **data):
        pass

    @torch.no_grad()
    def on_action(self, req):
        try:
            moves = []
            for i, a in enumerate(req.action):
                if a.validity == 0:
                    raw = proto_dict(a)
                    raw.pop("preview", None)
                    moves.append(dict(engine_index=i, action=raw))
            row = observe(self.seat, player_view(self.latest, self.seat), moves, self.history)
            row["public_history"] = list(self.public)
            inputs = batch([row], self.catalog)
            idx, _ = choose(self.model(**inputs)[0], inputs["act_keep"], top_p=.8, generator=self.rng)
            j = idx.item()
            self.history.append(memory_event(row, j))
            self.played[row["legal_actions"][j]["verb"]] += 1
            return ActionResponse(**response_for(moves, j))
        except Exception as exc:
            self.errors.append((self.seat, repr(exc)))
            return ActionResponse()


def play(seed, cards, model=None, catalog=None):
    require(low_level.version() == ENGINE, "gitcg version mismatch")
    decks = [Deck(ch, cards) for ch in CHARACTERS]
    cp = CreateParam(*decks, version=RULES)
    cp.set_attr(low_level.ATTR_STATE_CONFIG_RANDOM_SEED, seed)
    cp.set_attr(low_level.ATTR_CREATEPARAM_NO_SHUFFLE_0, 1)
    cp.set_attr(low_level.ATTR_CREATEPARAM_NO_SHUFFLE_1, 1)
    game = Game(create_param=cp)
    trace, errors, agents = [], [], []
    for seat in (0, 1):
        player = (Baseline(seat, trace, errors) if model is None else
                  Agent(seat, errors, model, catalog, torch.Generator().manual_seed(2*seed+seat)))
        agents.append(player)
        game.set_player(seat, player)
    game.start()
    for _ in range(1024):
        if errors or not game.is_running():
            break
        game.step()
    require(not errors, str(errors))
    if game.status() == GameStatus.ABORTED:
        raise RuntimeError(game.error())
    require(game.status() == GameStatus.FINISHED, "step budget exceeded")
    if model is not None:
        require(all(a.played for a in agents), "missing seat actions")
        counts = agents[0].played + agents[1].played
        return dict(seed=seed, top_p=.8, status=game.status().name, io_errors=len(errors),
                    rounds=game.round_number(), actions=sum(counts.values()), verbs=counts)
    return dict(schema=PROTOCOL, package=ENGINE, engine=low_level.version(), rules=RULES, seed=seed,
                decks=[asdict(d) for d in decks], winner=game.winner(), trace=trace,
                action_count=sum(s["kind"] == "action" for s in trace))


@torch.no_grad()
def evaluate(model, catalog, rows):
    n = offered = demonstrated = predicted = matched = 0
    total = conditional_loss = 0.
    for start in range(0, len(rows), 16):
        part = rows[start:start+16]
        inputs = batch(part, catalog)
        out = model(**inputs)
        choices, probs = choose(out[0], inputs["act_keep"], greedy=True)
        require((probs[~inputs["act_keep"]] == 0).all(), "unmasked padding")
        total += losses(out, part)["imitation"].item()*len(part)
        for r, j, scores in zip(part, choices.tolist(), out[0], strict=True):
            moves = r["legal_actions"]
            require(0 <= j < len(moves), "illegal prediction")
            n += 1
            if any(a.get("action_id") == f"card/{HELD}" for a in moves):
                offered += 1
                conditional_loss -= scores.log_softmax(-1)[r["chosen"]].item()
                demonstrated += moves[r["chosen"]].get("action_id") == f"card/{HELD}"
                predicted += moves[j].get("action_id") == f"card/{HELD}"
                matched += j == r["chosen"]
    return dict(rows=n, legal_predictions=n, imitation_ce=total/n,
                held_card_playable_rows=offered, held_card_demo_plays=demonstrated,
                held_card_greedy_plays=predicted, exact_matches_when_playable=matched,
                ce_when_playable=conditional_loss/offered if offered else None)


@torch.no_grad()
def timing(model, inputs):
    for _ in range(3):
        model(**inputs)
    runs = []
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(10):
            model(**inputs)
        runs.append(round((time.perf_counter()-t)*100, 3))
    return dict(trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                ms_per_batch=runs, median_ms=statistics.median(runs))


def gradient_probe(model, inputs, row):
    # Only differentiate one source representation, bypassing both prediction heads.
    source = inputs["act"][0, 0, 1].item()
    target = inputs["act"][0, 0, 2].item()
    other = next(i for i, e in enumerate(row["entities"], 1)
                 if e["side"] == "opponent" and e["kind"] == "character" and i not in (source, target))
    numbers = inputs["enc_num"].detach().clone().requires_grad_(True)
    memory = []
    hook = model.encoder.register_forward_hook(lambda module, args, output: memory.append(output))
    try:
        model(**dict(inputs, enc_num=numbers))
        grad, = torch.autograd.grad(memory[0][0, source, 0], numbers)
    finally:
        hook.remove()
    norm = grad[0, other].norm().item()
    require(norm > 0, "no cross-entity gradient")
    return dict(source_index=source, target_index=target, unrelated_opponent_index=other,
                derivative_norm=norm)


def run():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    store = Catalog()
    original, other = fixture(1729), fixture(1730)
    alternate = play(1732, [HELD if k == 321002 else k for k in CARDS])
    train, test = split_games([original, alternate], {HELD})
    rows = from_game(train[0])
    sample = rows[::7]
    x = batch(sample, store)
    model = Policy().eval()
    small = Policy(Config(width=128, heads=4)).eval()
    times = {m.cfg.width: timing(m, x) for m in (small, model)}
    probe = gradient_probe(model, x, sample[0])
    with torch.no_grad():
        before = losses(model(**x), sample)["total"].item()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = losses(model(**x), sample)
    loss["total"].backward()
    norms = {k: v.grad.norm().item() for k, v in model.named_parameters()
             if k in {"text.weight", "structure.weight", "resource.weight", "age.weight",
                      "cross.in_proj_weight", "target_step.weight_ih", "encoder.layers.0.self_attn.in_proj_weight"}}
    require(all(n > 0 for n in norms.values()), "inactive branch")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    model.eval()
    with torch.no_grad():
        after = losses(model(**x), sample)["total"].item()
    report = dict(purpose="interface validation only", cpu_threads=2, config=asdict(model.cfg),
                  gitcg=ENGINE, rules=RULES, torch=torch.__version__, encoder=ENCODER,
                  cached_definitions=len(store.index), frozen_features=not store.features.requires_grad,
                  timings=times, batch_size=len(sample), gradient_probe=probe, grad_norms=norms,
                  optimizer_steps=1, update_game=1729, eval_mode_loss_before=before, eval_mode_loss_after=after,
                  fixture_1729=evaluate(model, store, rows), fixture_1730=evaluate(model, store, from_game(other)),
                  held_card=HELD, heldout_1732=evaluate(model, store, from_game(test[0])),
                  live=play(1731, CARDS, model, store), unknown_definitions=sorted(store.missing))
    require(report["heldout_1732"]["held_card_playable_rows"] > 0, "no held-out opportunities")
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "report.json").write_text(data + "\n", encoding="utf8")
    print(data)


if __name__ == "__main__":
    run()
