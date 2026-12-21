"""CUDA imitation pilot. Read only local headless samples and select by validation NLL."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import zlib

import torch
from baseline.baseline import ENGINE, RULES
from .catalog import Catalog
from .features import batch
from .policy import Policy, losses


def batches(folder, games, rng):
    catalog = Catalog()
    groups = {s:[] for s in ("train","validation","test")}
    for split, target in groups.items():
        selected = [g for g in games if g["split"] == split]
        rng.shuffle(selected)
        for start in range(0,len(selected),20):
            rows = []
            for game in selected[start:start+20]:
                rows.extend(json.loads(zlib.decompress((folder/game["file"]).read_bytes())))
            rng.shuffle(rows)
            for offset in range(0,len(rows),64):
                chunk = rows[offset:offset+64]
                features = batch(chunk,catalog,indexed=True)
                labels = [{key:row[key] for key in ("chosen","outcome","next_public_count") if key in row}
                          for row in chunk]
                for label,row in zip(labels,chunk):
                    label["legal_actions"] = range(len(row["legal_actions"]))
                target.append((features,labels))
            print(split,start+len(selected[start:start+20]),flush=True)
    return groups, sorted(catalog.missing), catalog.features.cuda()


def epoch(model, groups, cards, optimizer=None):
    model.train(optimizer is not None)
    metrics = Counter()
    count = 0
    for features, rows in groups:
        inputs = {k:v.to("cuda",non_blocking=True) for k,v in features.items()}
        for name in ("entity_card","move_card","hist_cards","opp_card"):
            inputs[name] = cards[inputs[name].squeeze(-1).long()]
        with torch.set_grad_enabled(model.training):
            output = model(**inputs)
            result = losses(output,rows)
            if not torch.isfinite(result["total"]):
                raise ValueError("nonfinite loss")
            if model.training:
                optimizer.zero_grad(set_to_none=True)
                result["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
        scores = output[0].detach()
        labels = torch.tensor([row["chosen"] for row in rows],device="cuda")
        hits = scores.topk(min(3,scores.size(1))).indices == labels[:,None]
        metrics["top1"] += hits[:,0].sum().item()
        metrics["top3"] += hits.any(1).sum().item()
        metrics["nll"] += result["imitation"].item()*len(rows)
        metrics["uniform"] += inputs["act_keep"].sum(1).float().reciprocal().sum().item()
        count += len(rows)
    return {key:round(value/count,6) for key,value in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--previous",type=Path)
    parser.add_argument("--epochs",type=int,default=10)
    args = parser.parse_args()
    folder = args.folder/"samples" if (args.folder/"samples"/"games.json").exists() else args.folder
    info = json.loads((folder/"games.json").read_bytes())
    if info["engine"] != ENGINE or info["rules"] != RULES or args.epochs < 1:
        raise ValueError("data or epochs")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(info["seed"])
    rng = random.Random(info["seed"])
    model = Policy().cuda()
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    info.update(device=torch.cuda.get_device_name(),torch=str(torch.__version__),epochs=[])
    groups, info["missing_ids"], cards = batches(folder,info["games"],rng)
    info["rows"] = {s:sum(len(y) for x,y in items) for s,items in groups.items()}
    print(info["rows"],info["missing_ids"],flush=True)
    initial = {k:v.cpu() for k,v in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01,fused=True)
    checkpoint = args.folder/"best.pt"
    best = float("inf")
    report = args.folder/"metrics.json"
    for step in range(1,args.epochs+1):
        rng.shuffle(groups["train"])
        train = epoch(model,groups["train"],cards,optimizer)
        val = epoch(model,groups["validation"],cards)
        info["epochs"].append(dict(train=train,validation=val))
        print(step,train,val,flush=True)
        if val["nll"] < best:
            best = val["nll"]
            info["best_epoch"] = step
            torch.save({k:v.cpu() for k,v in model.state_dict().items()},checkpoint)
        report.write_text(json.dumps(info,indent=2),"utf8")
        if step-info["best_epoch"] >= 3:
            break
    for key,path in (("initial",None),("previous",args.previous),("selected",checkpoint)):
        if key == "previous" and path is None:
            continue
        model.load_state_dict(initial if path is None else torch.load(path,map_location="cpu",weights_only=True))
        info[key] = epoch(model,groups["test"],cards)
        print(key,info[key],flush=True)
    info["peak_bytes"] = torch.cuda.max_memory_allocated()
    report.write_text(json.dumps(info,indent=2),"utf8")


if __name__ == "__main__":
    main()
