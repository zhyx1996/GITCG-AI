"""Read-only CPU preflight for V3.3. Run as python -m nextgen.audit_v33."""
import os
if __name__ == "__main__":
    os.environ.update(GITCG_RULES="v7.3.0", GI_TCG_INFERENCE_DEVICE="cpu", CUDA_VISIBLE_DEVICES="")
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile
import torch
from agents.adapters import EXPERT_DECKS
from bridge import require
from . import mcp_bc, v32_pool, v2_online as online
from .rollout_pool import rollout_pool
from .v33 import V33Policy
from .v32 import V32Policy
from .adapt_cache import AdaptCache
from .opponent import vectors, read


def main():
    torch.set_num_threads(2)
    parent = Path("runs/v32-c2-01")
    start = parent/"last.pt"
    env = read(parent/"environment.json")
    require(online.digest(start) == read(parent/"metrics.json")[-1]["sha"], "parent mismatch")
    from .local_bc import SOURCE
    if (SOURCE/"mcp-bc.json.z").exists():
        samples, _ = mcp_bc.load(SOURCE, [{"mcp_bc_sha": read(SOURCE/"manifest.json")["sha256"]}])
    else:
        samples, _ = mcp_bc.load(parent, read(parent/"metrics.json"))
    multi = read(Path("runs/kaveh-check-02/selected.json"))
    decks = v32_pool.roster(multi)
    jobs = []
    for n in range(16):
        batch = list(v32_pool.focus_jobs(n, str, 356432100, decks, rotate=True))
        require(Counter(j["label"] for j in batch) == v32_pool.C1_COUNTS, "quotas")
        for a, b in zip(batch[::2], batch[1::2], strict=True):
            require((a["seat"], b["seat"]) == (0, 1) and all(
                a[k] == b[k] for k in ("seed","label","decks","rival")), "pairing")
        jobs.extend(batch)
    require(len({j["seed"] for j in jobs}) == 2048, "seed reuse")
    experts = {j["decks"][1]["id"]: j for j in jobs if j["label"] == "expert"}
    require(experts.keys() == set(EXPERT_DECKS), "expert coverage")
    selected = list(experts.values()) + [next(j for j in jobs if j["label"] == k)
                                        for k in ("current", "history", "dstcg")]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)/"v33-hand-01"
        root.mkdir()
        cache = AdaptCache(vectors(parent),root,start)
        require(cache.sha == env["cards"], "BGE mismatch")
        vectors(root).parent.mkdir(parents=True)
        copyfile(vectors(parent),vectors(root))
        (root/"environment.json").write_text(json.dumps(dict(cards=cache.sha,v33_patch=cache.catalog.patch_sha)))
        old = V32Policy().eval()
        old.load_state_dict(torch.load(start,map_location="cpu",weights_only=True))
        model = V33Policy().eval()
        model.inherit(old.state_dict())
        cp = root/"initial.pt"
        torch.save(model.state_dict(),cp)
        with rollout_pool(2,None,limit=2,devices=[torch.device("cpu")],adapt=cache) as pool:
            checks = [dict(j,learner=str(cp),seed=461000000+i,seat=i%2) for i,j in enumerate(selected)]
            futures = [pool.submit(online.rollout,j) for j in checks]
            games = []
            for job, f in zip(checks, futures, strict=True):
                g = f.result()
                online.validate_rollout(job, g)
                for row in g["actions"]:
                    if row["phase"] == "action":
                        require(row["pay31"][row["joint_chosen"]][0] == row["chosen"], "payment mismatch")
                games.append(g)
                print(g["label"],g["decks"],g["steps"],flush=True)
        rows = [r for g in games for r in g["actions"]]
        for row in rows:
            hands = {e["ref"] for e in row["entities"] if e["kind"] == "hand_card" and e["side"] == "self"}
            require({k for k,_ in row["state_costs"] if isinstance(k,str)} == hands, "hand snapshot mismatch")
        print("skill snapshots",Counter(r["phase"] for r in rows if any(
            isinstance(k,int) for k,_ in r["state_costs"])),flush=True)
        catalog = cache.catalog
        values, error = online.train.values_for(model,rows,catalog,"cpu",16)
        print("phases",Counter(r["phase"] for r in rows),"logp error",error,flush=True)
        worst = 0.
        with torch.no_grad():
            for offset in range(0,len(rows),16):
                group = rows[offset:offset+16]
                x = model.batch_inputs(group,catalog)
                y = old.batch_inputs(group,catalog)
                a,b,_ = model(**x)
                c,d,_ = old(**y)
                require(torch.equal(a.isfinite(),c.isfinite()),"legal mask mismatch")
                worst = max(worst,(a.softmax(-1)-c.softmax(-1)).abs().max().item(),
                            (b.sigmoid()-d.sigmoid()).abs().max().item())
        require(worst <= 1e-5,"migration drift")
        print("migration",worst,"BC",len(samples),flush=True)
        model.requires_grad_(False)
        model.hand_projection.requires_grad_(True)
        model.detail_gain.requires_grad_(True)
        # Exercise exactly the PPO losses, with no optimizer or parameter updates.
        class Probe:
            def zero_grad(self, **kw):
                model.zero_grad(**kw)
            def step(self):
                pass
        stats = online.train.update(model,Probe(),rows,online.advantages(games,values),
                                    catalog,"cpu",len(rows),.10,stage_b=True)
        norms = [p.grad.norm().item() for p in (model.hand_projection.weight,model.detail_gain)]
        print("gradient norms",norms,"loss",stats["loss"])
        require(all(0 < v < float("inf") for v in norms),"missing attachment gradients")
        require(not model.hand_projection.weight.any() and not model.detail_gain.item(),"modified weights")
        print("PASS",len(rows),"decisions",len(games),"games")


if __name__ == "__main__":
    main()
