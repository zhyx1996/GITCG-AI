"""Resumable long PPO run with fixed evaluation and historical checkpoints."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from agents.adapters import DECKS
from arena.match import match
from arena.pool import DeckPool
from bridge import require
from .catalog import Catalog
from .features import batch
from .policy import Policy


EXPERTS = ("raiden", "iansan", "moonbloom", "mozailu", "ailin", "consecrated")
OPPONENTS = ["expert"] * 154 + ["dstcg"] * 38 + ["rule"] * 26 + ["transformer"] * 38


def training_pool(size, with_openshen):
    if not with_openshen:
        return OPPONENTS[:]
    # Largest remainder rounding, including nonstandard batch sizes.
    weights = dict(expert=40, history=25, recent=15, openshen=15, dstcg=5)
    counts = {k: size*w//100 for k,w in weights.items()}
    for k in sorted(weights, key=lambda k: -(size*weights[k] % 100))[:size-sum(counts.values())]:
        counts[k] += 1
    return [k for k,n in counts.items() for _ in range(n)]


def arrange_cards(deck, seed, seat):
    result = dict(deck)
    indexed = sorted(enumerate(deck["cards"]), key=lambda pair: sha256(
        f"{seed}:{seat}:{pair[0]}:{pair[1]}".encode()).digest())
    result["cards"] = [value for _, value in indexed]
    return result


def load_arena(path):
    return DeckPool(path)


def seats(seed, opponent, seat, learner, rival):
    require(seat in (0, 1), "invalid seat")
    names = [opponent, opponent]
    names[seat] = "transformer"
    ordered = (learner, rival) if seat == 0 else (rival, learner)
    return names, [arrange_cards(d, seed, i) for i, d in enumerate(ordered)]


def choose_deck(rng, arena, kind, opponent_deck):
    if kind == "same":
        return dict(opponent_deck)
    if kind == "preset":
        return dict(DECKS[rng.choice(EXPERTS)])
    row = rng.choice(arena.teams[rng.choice(sorted(arena.teams))])
    return dict(id=row["id"], characters=row["characters"], cards=row["cards"])


def plan_decks(rng, arena, opponent, index):
    if opponent == "openshen":
        return arena.pair(rng)
    if opponent == "expert":
        rival = dict(DECKS[rng.choice(EXPERTS)])
        pick = index % 10
        learner = choose_deck(rng, arena, "same" if pick == 9 else
                              "preset" if pick >= 7 else "arena", rival)
    else:
        rival = dict(DECKS[rng.choice(EXPERTS)]) if opponent != "bench" else dict(DECKS["bench"])
        learner = choose_deck(rng, arena, "arena", rival)
    return [learner, rival]


def rollout(job):
    seed, opponent, seat, rival_path, learner_path, decks = job
    names, decks = seats(seed, opponent, seat, *decks)
    require(opponent != "transformer" or rival_path, "missing historical weights")
    options = dict(learner=seat, rival=rival_path)
    try:
        with TemporaryDirectory() as tmp:
            result, record = match(names, decks, seed, Path(tmp) / "match",
                                   checkpoint=learner_path, headless=True,
                                   no_shuffle=True, **options)
    except RuntimeError as error:
        message = retryable_engine_error(error)
        if message:
            return dict(engine_error=True, error=message[:300], seed=seed,
                        opponent=opponent, seat=seat)
        raise
    require(result["agents"][1-seat] == opponent and result["agents"][seat] == "transformer",
            "wrong rollout opponent")
    actions = []
    for row in record:
        meta = row.pop("provenance")
        if meta["method"] == "forced" or meta["seat"] != seat:
            continue
        row["old_logp"] = meta["old_logp"]
        actions.append(row)
    outcome = .5 if result["winner"] is None else float(result["winner"] == seat)
    for row in actions:
        row["outcome"] = outcome
    return dict(game=seed, seat=seat, agents=result["agents"], decks=result["decks"],
                rival=rival_path if opponent == "transformer" else None, outcome=outcome, actions=actions,
                steps=len(record), winner=result["winner"])


@torch.no_grad()
def values_for(model, rows, catalog, device):
    result = []
    for start in range(0, len(rows), 128):
        features = getattr(model, "batch_inputs", batch)(rows[start:start + 128], catalog)
        group = rows[start:start + 128]
        scores, values, _ = model(**{k: v.to(device) for k, v in features.items()})
        chosen = torch.tensor([r["chosen"] for r in group], device=device)
        old = scores.new_tensor([r["old_logp"] for r in group])
        actual = torch.distributions.Categorical(logits=scores).log_prob(chosen)
        require((actual - old).abs().max().item() < .01, "behavior mismatch")
        result.extend(values.sigmoid().tolist())
    return result


def gae_advantages(value, outcome, gamma=.995, decay=.95):
    advantages = [0.] * len(value)
    previous = 0.
    for index in reversed(range(len(value))):
        reward = outcome if index == len(value) - 1 else 0.
        delta = reward + gamma * previous - value[index]
        previous = value[index]
        advantages[index] = delta + gamma * decay * (advantages[index + 1]
                                                    if index + 1 < len(value) else 0.)
    return advantages


def save_model(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temporary)
    temporary.replace(path)


def update(model, optimizer, rows, advantages, catalog, device, epochs, bc=None):
    advantages = torch.tensor(advantages, dtype=torch.float32)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    metrics = Counter()
    for _ in range(epochs):
        order = torch.randperm(len(rows)).tolist()
        for start in range(0, len(order), 128):
            indices = order[start:start + 128]
            group = [rows[index] for index in indices]
            encode = getattr(model, "batch_inputs", batch)
            features = {key: value.to(device) for key, value in encode(group, catalog).items()}
            scores, values, _ = model(**features)
            chosen = torch.tensor([row["chosen"] for row in group], device=device)
            old = torch.tensor([row["old_logp"] for row in group], device=device)
            target = torch.tensor([row["outcome"] for row in group], device=device)
            advantage = advantages[indices].to(device)
            policy = torch.distributions.Categorical(logits=scores)
            log_ratio = policy.log_prob(chosen) - old
            ratio = log_ratio.exp()
            with torch.no_grad():
                metrics.update(kl=(ratio - 1 - log_ratio).sum().item(),
                               clip_fraction=((ratio - 1).abs() > .2).sum().item(),
                               entropy=policy.entropy().sum().item(),
                               brier=(values.sigmoid()-target).square().sum().item())
            clipped = ratio.clamp(.8, 1.2)
            surrogate = torch.minimum(ratio * advantage, clipped * advantage).mean()
            loss = -surrogate + .5 * F.binary_cross_entropy_with_logits(values, target)
            loss -= .01 * policy.entropy().mean()
            if bc is not None:
                imitation = bc(model)
                metrics["aux_loss" if hasattr(bc,"digest") else "bc_nll"] += imitation.detach().item() * len(group)
                loss = loss + bc.weight * imitation
            require(torch.isfinite(loss).item(), "invalid PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    return {k: v / (epochs * len(rows)) for k, v in metrics.items()}


def ppo_batch(model, optimizer, trajectories, catalog, device, epochs, bc=None):
    model.eval()
    actions, advantages, lengths = [], [], []
    for trajectory in trajectories:
        values = values_for(model, trajectory["actions"], catalog, device)
        advantages.extend(gae_advantages(values, trajectory["outcome"]))
        actions.extend(trajectory["actions"])
        lengths.append(len(trajectory["actions"]))
    require(len(actions) > 0, "empty rollout")
    metrics = update(model, optimizer, actions, advantages, catalog, device, epochs, bc)
    return dict(**metrics, games=len(trajectories), decisions=len(actions),
                decisions_per_game=sum(lengths) / max(1, len(lengths)),
                outcome_mean=sum(t["outcome"] for t in trajectories) / max(1, len(trajectories)))


ENGINE_RETRY_MARKERS = (
    "invalid int32: NaN",
    "Selected dice doesn't meet requirement",
    # The Node strategy worker runs inside a 3s VM watchdog. A single busy
    # strategy decision must abandon this game rather than the whole batch.
    "Script execution timed out after 3000ms",
)


def retryable_engine_error(error):
    """Return a replayable simulator/strategy failure, never an arbitrary bug.

    arena.match wraps callback failures as RuntimeError([...]), so the marker
    can be repr-escaped (e.g. ``doesn\\'t``) and the message may be a list.
    Normalize through unicode_escape only for matching; return the original
    diagnostic for logs. All listed failures only invalidate this rollout: the
    retry uses a fresh state seed and its complete trajectory is recomputed.
    """
    raw = str(error)
    # A RuntimeError from the simulator lists each seat error as a Python repr.
    # Decode escaped quotes/backslashes so markers are independent of wrapping.
    try:
        message = raw.encode("utf-8").decode("unicode_escape")
    except UnicodeError:
        message = raw
    return raw if any(marker in raw or marker in message for marker in ENGINE_RETRY_MARKERS) else None


def eval_play(job):
    seed, opponent, seat, learner_deck, rival_deck, checkpoint = job
    agent = "expert" if opponent == "expert-mirror" else opponent
    names, decks = seats(seed, agent, seat, learner_deck, rival_deck)
    try:
        with TemporaryDirectory() as tmp:
            result, records = match(names, decks, seed, Path(tmp) / "match",
                              checkpoint=checkpoint, headless=True, no_shuffle=True)
    except RuntimeError as error:
        message = retryable_engine_error(error)
        if message:
            return dict(engine_error=True, error=message[:300], game=seed,
                        opponent=opponent, seat=seat)
        raise
    require(result["agents"][1-seat] == agent and result["agents"][seat] == "transformer"
            and result["decks"][seat] == learner_deck["id"]
            and result["decks"][1-seat] == rival_deck["id"], "invalid matchup")
    turns = [r for r in records if r["provenance"]["seat"] == seat]
    rich = [r for r in turns if r["entities"][0]["features"].get("dice_count",0)>=6]
    return dict(high_dice=len(rich), early_end=sum(r["provenance"]["verb"]=="end_round" for r in rich),
                skills=sum(r["provenance"]["verb"]=="use_skill" for r in turns),
                seed=seed, agents=result["agents"], decks=result["decks"],
                winner=result["winner"], checkpoint=str(checkpoint),
                opponent=opponent, seat=seat, won=result["winner"] == seat,
                steps=result["steps"], rounds=result["rounds"])


def evaluation_jobs(arena, checkpoint, repeats, arena_games, presets, base=35100):
    jobs = []
    rng = random.Random(base)
    for opponent in ("rule", "dstcg", "expert"):
        allowed = list(EXPERTS) if opponent == "expert" else sorted(set(DECKS) - {"bench"})
        for repeat in range(repeats):
            for index in range(arena_games):
                learner = choose_deck(rng, arena, "arena", None)
                rival = dict(DECKS[allowed[(index + repeat) % len(allowed)]])
                seed = base + repeat * 100003 + index
                for seat in (0, 1):
                    jobs.append((seed, opponent, seat, learner, rival, checkpoint))
    if presets:
        for repeat in range(repeats):
            for index, deck in enumerate(EXPERTS):
                rival = dict(DECKS[deck])
                learner = dict(rival)
                seed = base + repeat * 100003 + 1000 + index
                for seat in (0, 1):
                    jobs.append((seed, "expert-mirror", seat, learner, rival, checkpoint))
    return jobs


def retry_jobs(pool, jobs, function, limit=4):
    results = [None] * len(jobs)
    failures = [[] for _ in jobs]
    pending = list(range(len(jobs)))
    for attempt in range(limit + 1):
        work = []
        for i in pending:
            job = list(jobs[i])
            job[0] += attempt * 1000003
            if attempt % 2 and len(job) > 2 and job[2] in (0, 1):
                job[2] = 1 - job[2]
            work.append(tuple(job))
        failed = []
        for i, row in zip(pending, pool.map(function, work), strict=True):
            if row.get("engine_error"):
                failures[i].append(row.get("error", "simulator error"))
                failed.append(i)
            else:
                results[i] = dict(row, retry=attempt, engine_retries=failures[i])
        if not failed:
            return results
        pending = failed
    details = [(index, jobs[index][0:3], failures[index]) for index in pending]
    raise RuntimeError(f"{len(pending)} simulator failures after {limit + 1} seeds: {details}")


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), "utf8")
    temp.replace(path)


def summarize(results):
    summary = {}
    for kind in sorted(set(result["opponent"] for result in results)):
        rows = [result for result in results if result["opponent"] == kind]
        wins = sum(result["won"] for result in rows)
        summary[kind] = dict(wins=wins, games=len(rows), win_rate=wins / len(rows))
    summary["score"] = (.65 * summary["expert"]["win_rate"]
                        + .20 * summary["dstcg"]["win_rate"]
                        + .10 * summary["rule"]["win_rate"]
                        + .05 * summary["expert-mirror"]["win_rate"])
    return summary


def compare(pool, jobs, history, output):
    # A failure in any model invalidates both seats for every model on that seed.
    paths = [output.parent.parent / ("baseline.json" if e["label"] == "initial"
             else e["label"] + "/evaluation.json") for e in history]
    previous = [json.loads(p.read_text("utf8"))["games"] for p in paths]
    weights = [e["checkpoint"] for e in history] + [jobs[0][-1]]
    groups = previous + [[None] * len(jobs)]
    work = []
    for i, job in enumerate(jobs):
        retry = max((g[i]["retry"] for g in previous), default=0)
        for k, rows in enumerate(groups):
            if rows[i] is None or rows[i]["retry"] != retry:
                work.append((i,k,retry))
    heartbeat = (output.parent.parent if history else output.parent) / "heartbeat.json"
    while work:
        tasks = [(jobs[i][0]+n*1000003, *jobs[i][1:-1], weights[k]) for i,k,n in work]
        failed = set()
        for count, ((i,k,n), row) in enumerate(zip(work,pool.map(eval_play,tasks),strict=True), 1):
            if count % 10 == 0:
                write_json(heartbeat, dict(done=count,total=len(work),output=str(output)))
            if row.get("engine_error"):
                require(n < 4, "paired retries exhausted")
                failed.add((i//2,n+1))
            else:
                groups[k][i] = dict(row,retry=n)
        work = [(2*i+j,k,n) for i,n in sorted(failed) for j in (0,1)
                for k in range(len(groups))]
    for path, rows in zip(paths+[output], groups, strict=True):
        write_json(path, dict(summary=summarize(rows),games=rows))
    for entry, rows in zip(history, previous, strict=True):
        entry.update(summarize(rows))
    return summarize(groups[-1])


def run(args):
    require(torch.cuda.is_available() and args.device == "cuda", "CUDA is required")
    os.environ["GI_TCG_INFERENCE_DEVICE"] = "cuda" if args.inference_gpu else "cpu"
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    random.seed(42)
    device = torch.device("cuda")
    catalog = Catalog()
    teacher = None
    if args.bc_weight:
        from .ppo_bc import ExpertBatches
        teacher = ExpertBatches(catalog,args.bc_weight)
    if args.mcp_group:
        from .ppo_mcp import MCPBatches
        teacher = MCPBatches(catalog, args.mcp_group=="G2")
    arena = load_arena(args.pool)
    args.out.mkdir(parents=True, exist_ok=True)
    state_path = args.out / "state.json"
    resume = args.out / "resume.pt"
    config = {k: str(v) for k,v in vars(args).items() if k != "workers"}
    # Old checkpoints have no pool flag. Keep their exact RNG schedule on resume.
    use_shen = args.openshen_pool
    if use_shen is None:
        use_shen = not (args.matched or args.mcp_group)
    if not use_shen:
        config.pop("openshen_pool")
    else:
        config["openshen_pool"] = "v1"
    if args.mcp_group:
        config["mcp_hash"] = teacher.digest
    else:
        config.pop("mcp_group")
    config["initial_hash"] = sha256(args.initialize.read_bytes()).hexdigest()
    config["pool_hash"] = sha256(args.pool.read_bytes()).hexdigest()
    current_path = args.out / "current.pt"
    initial_path = args.out / "initial.pt"
    initial = torch.load(args.initialize, map_location="cpu", weights_only=True)
    if "ledger_flags.weight" in initial:
        from .ledger_policy import LedgerPolicy
        require(not args.split_value, "V2 uses its own value head")
        model = LedgerPolicy().to(device).eval()
    else:
        model = Policy().to(device).eval()
    if resume.exists():
        if args.split_value and model.critic is None:
            model.split_value()
        saved = torch.load(resume, weights_only=True, map_location="cpu")
        previous = saved["config"]
        if args.openshen_pool is None and "openshen_pool" not in previous:
            config.pop("openshen_pool", None)
            use_shen = False
        old_total = int(previous["total_games"])
        require(previous == config or (
            args.total_games > old_total and old_total % args.batch_games == 0
            and saved["state"]["batch"] * args.batch_games == old_total
            and saved["state"]["offset"] == 0
            and dict(previous, total_games=str(args.total_games)) == config
        ), "resume configuration changed")
        state = saved["state"]
        if isinstance(model, Policy):
            model.restore_state(saved["model"])
        else:
            model.load_state_dict(saved["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        del saved
    else:
        require(not any(args.out.iterdir()), "new PPO run requires an empty directory")
        if isinstance(model, Policy):
            model.restore_state(initial)
        else:
            model.load_state_dict(initial)
        if args.split_value and model.critic is None:
            model.split_value()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        save_model(model, initial_path)
        state = dict(version=2, batch=0, offset=0, history=[], selected=None)

    def persist():
        tmp = resume.with_suffix(".tmp")
        torch.save(dict(config=config, state=state, model=model.state_dict(),
                        optimizer=optimizer.state_dict(), rng=torch.get_rng_state()), tmp)
        tmp.replace(resume)
        write_json(state_path, state)

    persist()
    save_model(model, current_path)
    workers = args.workers
    with ProcessPoolExecutor(workers) as pool:
        if not (args.out / "baseline.json").exists():
            baseline_jobs = evaluation_jobs(arena, str(initial_path), args.eval_repeats,
                                            args.eval_arena_games, True, base=args.eval_seed)
            baseline = compare(pool, baseline_jobs, [], args.out / "baseline.json")
            print(dict(event="baseline", **baseline), flush=True)
        baseline = json.loads((args.out / "baseline.json").read_text("utf8"))["summary"]
        if state["selected"] is None:
            entry = dict(label="initial", checkpoint=str(initial_path), **baseline)
            state.update(selected=entry, history=[entry])
            persist()
        shutil.copyfile(state["selected"]["checkpoint"], args.out / "best.pt")
        for batch in range(state["batch"], (args.total_games + args.batch_games - 1)
                           // args.batch_games):
            folder = args.out / f"batch-{batch + 1:03}"
            folder.mkdir(exist_ok=True)
            rng = random.Random(args.payload_seed + batch * args.batch_games)
            game_count = min(args.batch_games, args.total_games - batch * args.batch_games)
            opponents = training_pool(args.batch_games, use_shen)
            if args.matched:
                require(args.batch_games==128,"matched schedule expects 128 games")
                opponents = ["expert"]*26 + ["rule"]*38 + ["dstcg"]*38 + ["transformer"]*26
            if args.mcp_group and not use_shen:
                opponents = ["expert"]*115 + ["dstcg"]*38 + ["rule"]*26 + ["history"]*51 + ["recent"]*26
            rng.shuffle(opponents)
            jobs = []
            frozen = [session for session in state["history"] if session["checkpoint"] !=
                      str(args.initialize)]
            for index in range(game_count):
                seed = args.payload_seed + batch * args.batch_games + index
                opponent = opponents[index % len(opponents)]
                rival = (str(args.initialize) if not frozen else
                         frozen[rng.randrange(len(frozen))]["checkpoint"])
                if args.matched:
                    rival = rng.choice([str(args.initialize),"runs/gpu500/best.pt"])
                if opponent in ("history","recent"):
                    rival = (state["history"][-1]["checkpoint"] if opponent=="recent" else
                             rng.choice([str(args.initialize),"runs/scale5000-v1/E/best.pt","runs/gpu500/best.pt"]))
                    opponent = "transformer"
                learner = str(current_path)
                decks = plan_decks(rng, arena, opponent, index)
                jobs.append((seed, opponent, index % 2, rival, learner, decks))
            for start in range(state["offset"], game_count, args.update_games):
                trajectories = retry_jobs(pool, jobs[start:start + args.update_games], rollout)
                if teacher is not None:
                    teacher.reset(args.payload_seed + batch*args.batch_games + start)
                metric = ppo_batch(model, optimizer, trajectories, catalog, device, args.epochs, teacher)
                state["offset"] = start + len(trajectories)
                save_model(model, current_path)
                audit = [{k:v for k,v in t.items() if k != "actions"} for t in trajectories]
                write_json(folder / f"update-{start:04}.json", dict(metrics=metric, games=audit))
                persist()
                print(dict(event="update", batch=batch + 1, offset=state["offset"], **metric),
                      flush=True)
            progression = dict(batch=batch + 1, games=(batch + 1) * args.batch_games,
                               opponents=dict(Counter(row[1] for row in jobs)),
                               checkpoint=str(current_path))
            if use_shen:
                progression["pool_roles"] = dict(Counter(opponents[:game_count]))
            write_json(folder / "progress.json", progression)
            if (batch + 1) * args.batch_games % args.eval_every:
                state["batch"] = batch + 1
                state["offset"] = 0
                persist()
                continue
            label = f"batch-{batch + 1:03}"
            selected_path = folder / "selected.pt"
            shutil.copyfile(current_path, selected_path)
            fixed = evaluation_jobs(arena, str(selected_path), args.eval_repeats,
                                    args.eval_arena_games, True, base=args.eval_seed)
            summary = compare(pool, fixed, state["history"], folder / "evaluation.json")
            state["history"].append(dict(label=label, checkpoint=str(selected_path), **summary))
            state["selected"] = max(state["history"], key=lambda row: row["score"])
            shutil.copyfile(state["selected"]["checkpoint"], args.out / "best.pt")
            state.update(batch=batch + 1, offset=0)
            persist()
            print(dict(event="evaluation", selected=state["selected"]["label"], **summary),
                  flush=True)
    shutil.copyfile(current_path, args.out / "last.pt")
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initialize", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pool", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/arena/decks.jsonl")
    parser.add_argument("--total-games", type=int, default=2048)
    parser.add_argument("--batch-games", type=int, default=256)
    parser.add_argument("--update-games", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=256)
    parser.add_argument("--eval-repeats", type=int, default=2)
    parser.add_argument("--eval-arena-games", type=int, default=24)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--payload-seed", type=int, default=620000)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--inference-gpu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bc-weight",type=float,default=0.)
    parser.add_argument("--mcp-group",choices=["G1","G2"])
    parser.add_argument("--matched",action="store_true")
    parser.add_argument("--split-value", action="store_true")
    parser.add_argument("--eval-seed",type=int,default=35100)
    parser.add_argument("--openshen-pool", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    require(not (args.matched and args.openshen_pool), "matched uses its fixed historical pool")
    require(args.batch_games % args.update_games == 0, "batch must divide into updates")
    require(args.eval_every % args.batch_games == 0, "evaluation must align with batches")
    require(args.total_games % args.eval_every == 0, "evaluation boundary required")
    print(run(args), flush=True)


if __name__ == "__main__":
    main()
