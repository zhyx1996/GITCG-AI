"""Frozen G experiment inputs. Only train-split MCP decisions enter auxiliary losses."""
import random
from pathlib import Path
import torch
from torch.nn import functional as F
from .features import batch
from .offline import mcp_examples
from hashlib import sha256

class MCPBatches:
    weight = 1.
    def __init__(self, catalog, imitation):
        self.catalog = catalog
        self.imitation = imitation
        self.rows = []
        self.seen = set()
        digest = sha256()
        for name in ('3001-3020','4001-4020','5001-6104-20261222','6003-6008','6009-6025'):
            folder = Path('runs/training-material') / ('mcp-'+name)
            for file in ('manifest.json','candidates.jsonl'):
                digest.update((folder/file).read_bytes())
            for split, _, records in mcp_examples(folder):
                if split != 'train':
                    continue
                for row, _ in records:
                    if len(row['legal_actions']) > 1:
                        self.rows.append(row)
        self.digest = digest.hexdigest()
        print('MCP train choices',len(self.rows),'wins',sum(r['outcome']==1 for r in self.rows),flush=True)

    def reset(self, seed):
        self.pending = random.Random(seed).sample(self.rows, 16)

    def __call__(self, model):
        if not self.pending:
            return next(model.parameters()).new_zeros(())
        rows, self.pending = self.pending, []
        encode = getattr(model, "batch_inputs", batch)
        x = {k:v.cuda() for k,v in encode(rows,self.catalog).items()}
        logits, values, _ = model(**x)
        y = torch.tensor([r['outcome'] for r in rows],device='cuda',dtype=torch.float)
        loss = .1 * F.binary_cross_entropy_with_logits(values,y)
        if self.imitation and (y==1).any():
            actions = torch.tensor([r['chosen'] for r in rows],device='cuda')
            loss = loss + .25 * F.cross_entropy(logits[y==1],actions[y==1])
        return loss
