"""Stateless JSON-lines inference for a future UI adapter. No game or network access."""
import json
import os
import sys
import torch
from nextgen.catalog import Catalog
from nextgen.features import batch
from nextgen.policy import Policy
from nextgen.sampling import choose

VERSION='gitcg-visible-v1'

class Inference:
    def __init__(self,seed=42,checkpoint=None,*,top_p=.8):
        self.top_p=top_p
        torch.set_num_threads(2)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.policy=Policy().eval().requires_grad_(False)
        self.trained = checkpoint is not None
        if self.trained:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if "ledger_flags.weight" in state:
                from nextgen.ledger_policy import LedgerPolicy
                with torch.random.fork_rng():
                    self.policy = LedgerPolicy().eval().requires_grad_(False)
                self.policy.load_state_dict(state)
            else:
                self.policy.restore_state(state)
        self.catalog=Catalog()
        requested = os.environ.get("GI_TCG_INFERENCE_DEVICE", "cpu")
        self.device = torch.device(requested if requested == "cuda" and
                                   torch.cuda.is_available() else "cpu")
        self.policy.to(self.device)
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
        encode = getattr(self.policy, "batch_inputs", batch)
        x={key: value.to(self.device) for key, value in encode([row],self.catalog).items()}
        logits=self.policy(**x)[0]
        idx,probs=choose(logits,x['act_keep'],top_p=self.top_p,generator=self.rng)
        self.last_logp=probs[0,idx.item()].log().item()
        return dict(schema=VERSION,request_id=request['request_id'],action=idx.item(),trained=self.trained)

if __name__=='__main__':
    engine=Inference()
    for line in sys.stdin:
        try: print(json.dumps(engine.decide(json.loads(line))),flush=True)
        except Exception as ex:print(json.dumps(dict(error=type(ex).__name__)),flush=True)
