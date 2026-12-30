"""Stateless JSON-lines inference for a future UI adapter. No game or network access."""
import json
from functools import lru_cache
from pathlib import Path
import os
import sys
from uuid import uuid4

import torch
from nextgen.catalog import Catalog
from nextgen.features import batch
from nextgen.policy import Policy
from nextgen.sampling import choose, payment_distribution

VERSION='gitcg-visible-v1'
rollout_pipe = None


@lru_cache(maxsize=8)
def _encoder(key):
    from nextgen.ledger import ledger_batch
    state = torch.load(key[0], map_location='meta', weights_only=True, mmap=True)
    if "hand_projection.weight" in state:
        from nextgen.v33 import hand_batch
        return hand_batch
    return ledger_batch if 'ledger_flags.weight' in state else batch


@lru_cache(maxsize=2)
def _worker_catalog(v33=False):
    cat = Catalog()
    if v33:
        from nextgen.v33_catalog import extend
        extend(cat)
    return cat


def _load_policy(checkpoint, device, seed):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True) if checkpoint else None
    # Construction is CPU-only. Keep each game's sampling generator independent.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if state is not None and 'ledger_flags.weight' in state:
            from nextgen.ledger_policy import LedgerPolicy
            if 'dynamics.score.weight' in state:
                from nextgen.v3 import V3Policy
                if "dynamics.fusion.out.weight" in state:
                    from nextgen.v33_fusion import LegacyFusionPolicy
                    policy = LegacyFusionPolicy()
                elif "hand_projection.weight" in state:
                    from nextgen.v33 import V33Policy
                    policy = V33Policy()
                elif "dice_projection.weight" in state:
                    from nextgen.v32 import V32Policy
                    policy = V32Policy()
                elif "payment.score.weight" in state:
                    from nextgen.v31 import V31Policy
                    policy = V31Policy()
                else:
                    policy = V3Policy()
            else:
                policy = LedgerPolicy()
            policy.load_state_dict(state)
        else:
            policy = Policy()
            if state is not None:
                policy.restore_state(state)
    if checkpoint and (Path(checkpoint).parent.name in ("v32-adapt-01-last2", "v32-b-01", "v32-c1-01", "v32-c2-01", "v33-hand-01")
                       or ((Path(checkpoint).parent/"environment.json").is_file() and
                           json.loads((Path(checkpoint).parent/"environment.json").read_bytes()).get("arm") in ("full","last2"))):
        from nextgen.adapt_cache import AdaptCache
        from nextgen.opponent import vectors, read
        root = Path(checkpoint).parent
        cache = AdaptCache(vectors(root), root, checkpoint)
        if cache.sha != read(root/"environment.json")["cards"]:
            raise ValueError("Opponent BGE mismatch")
        catalog = cache.catalog
    else:
        catalog = Catalog()
    if hasattr(policy, "hand_projection"):
        if not hasattr(catalog, "patch_sha"):
            from nextgen.v33_catalog import extend
            extend(catalog, getattr(catalog, "tuned_encoder", None))
        stamp = Path(checkpoint).parent/"environment.json"
        if stamp.is_file():
            expected = json.loads(stamp.read_bytes()).get("v33_patch")
            if expected and expected != catalog.patch_sha:
                raise ValueError("V3.3 supplemental vectors changed")
    return policy.eval().requires_grad_(False).to(device), catalog


@lru_cache(maxsize=3)
def _cached_policy(path, mtime_ns, size, device):
    # Online rollouts use immutable numbered snapshots, never a training model.
    return _load_policy(path, device, 42)


@lru_cache(maxsize=8)
def _preparation_enabled(key):
    state = torch.load(key[0],map_location="meta",weights_only=True,mmap=True)
    return "deck_token.project.weight" in state


@lru_cache(maxsize=8)
def _payment_version(key):
    state = torch.load(key[0],map_location="meta",weights_only=True,mmap=True)
    return 32 if "dice_projection.weight" in state else 31 if "payment.score.weight" in state else 0


class Inference:
    @property
    def payment_version(self):
        if hasattr(self, "remote"):
            return _payment_version(self.remote[0])
        if hasattr(self.policy, "dice_projection"):
            return 32
        return 31 if hasattr(self.policy, "payment") else 0

    @property
    def payments_enabled(self):
        return bool(self.payment_version)

    @property
    def preparation_enabled(self):
        if hasattr(self, "remote"):
            return _preparation_enabled(self.remote[0])
        return hasattr(self.policy,"deck_token")

    def __init__(self,seed=42,checkpoint=None,*,top_p=.8):
        self.top_p=top_p
        if rollout_pipe is not None and checkpoint:
            path = Path(checkpoint).resolve()
            stat = path.stat()
            self.remote = (str(path), stat.st_mtime_ns, stat.st_size), uuid4().hex, seed, top_p
            self.trained = True
            return
        torch.set_num_threads(2)
        self.trained = checkpoint is not None
        requested = os.environ.get('GI_TCG_INFERENCE_DEVICE', 'cpu')
        self.device = (torch.device('cuda', torch.cuda.current_device())
                       if requested == 'cuda' and torch.cuda.is_available() else torch.device('cpu'))
        if checkpoint and os.getenv('V2_CACHE_INFERENCE') == '1':
            path = Path(checkpoint).resolve()
            stat = path.stat()
            self.policy, self.catalog = _cached_policy(path, stat.st_mtime_ns, stat.st_size, self.device)
        else:
            self.policy, self.catalog = _load_policy(checkpoint, self.device, seed)
        self.rng=torch.Generator(device=self.device).manual_seed(seed)

    @torch.inference_mode()
    def decide(self,request):
        if request['schema']!=VERSION:raise ValueError('schema')
        row=request['row']
        if not row['legal_actions'] or any(k in row for k in ('outcome','chosen','provenance','next_public_count')):
            raise ValueError('not a decision')
        for e in row['entities']:
            if e['side']=='opponent' and (e['kind']=='hand_card' or
                    any(k.startswith('dice_') and k!='dice_count' for k in e['features'])):
                raise ValueError('opponent private information')
        if hasattr(self, 'remote'):
            # Keep CPU collation parallel. Only compact indices cross the pipe.
            encode = _encoder(self.remote[0])
            features = encode([row], _worker_catalog(encode.__name__ == "hand_batch"), indexed=True)
            rollout_pipe.send((*self.remote, {k: v[0].numpy() for k,v in features.items()}))
            if not rollout_pipe.poll(120):
                raise TimeoutError('rollout inference timed out')
            reply = rollout_pipe.recv()
            if isinstance(reply, str):
                raise RuntimeError(reply)
            action, self.last_logp = reply
            return dict(schema=VERSION, request_id=request['request_id'], action=action, trained=True)
        encode = getattr(self.policy, "batch_inputs", batch)
        x={key: value.to(self.device) for key, value in encode([row],self.catalog).items()}
        logits=self.policy(**x)[0]
        if "pay_data" in x and self.payment_version == 32:
            probs = payment_distribution(logits,x["pay_keep"],x["pay_data"][...,0].long(),
                                         x["act_keep"],self.top_p)
            idx = torch.multinomial(probs,1,generator=self.rng)
        else:
            idx,probs=choose(logits,x.get("pay_keep",x['act_keep']),top_p=self.top_p,generator=self.rng)
        self.last_logp=probs[0,idx.item()].log().item()
        return dict(schema=VERSION,request_id=request['request_id'],action=idx.item(),trained=self.trained)

if __name__=='__main__':
    engine=Inference()
    for line in sys.stdin:
        try: print(json.dumps(engine.decide(json.loads(line))),flush=True)
        except Exception as ex:print(json.dumps(dict(error=type(ex).__name__)),flush=True)
