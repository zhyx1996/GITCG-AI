"""Use the original v1 policy directly for single targets; preserve ordered extra targets."""
import torch

from legacy.model import Config, EntityPolicy as OriginalPolicy, collect_vocab, collate as original_collate

SCHEMA_VERSION = 2


def collate(rows, vocab, device=None):
    batch = original_collate(rows, vocab)
    n = max(len(a.get("extra_targets", [])) for r in rows for a in r["legal_actions"])
    if n:
        index = torch.zeros((*batch["act_keep"].shape, n), dtype=torch.long)
        for b, row in enumerate(rows):
            refs = {x["ref"]: i for i, x in enumerate(row["entities"], 1)}
            for j, a in enumerate(row["legal_actions"]):
                for k, ref in enumerate(a.get("extra_targets", [])):
                    if ref not in refs or not a.get("target"):
                        raise ValueError("missing or invisible ordered target")
                    index[b, j, k] = refs[ref]
        batch["extra_targets"] = index
    return {k: v.to(device) for k, v in batch.items()} if device else batch


class EntityPolicy(OriginalPolicy):
    def forward(self, enc, enc_num, enc_keep, act, act_num, act_keep, extra_targets=None):
        if extra_targets is None:
            return super().forward(enc, enc_num, enc_keep, act, act_num, act_keep)
        # Evaluate each (source, target) in one encoder pass. Keep one output per RPC
        # candidate. Position-weighted pooling is a baseline, not a learned interaction.
        targets = torch.cat([act[..., 2:3], extra_targets], dim=-1)
        n = targets.size(-1)
        expanded = act.unsqueeze(2).expand(-1, -1, n, -1).clone()
        expanded[..., 2] = targets
        keep = targets.ne(0)
        keep[..., 0] = act_keep
        scores, value = super().forward(enc, enc_num, enc_keep, expanded.flatten(1, 2),
                                        act_num.repeat_interleave(n, dim=1), keep.flatten(1, 2))
        scores = scores.reshape_as(keep).masked_fill(~keep, 0)
        weights = keep / torch.arange(1, n+1, device=act.device)
        pooled = (scores * weights).sum(-1) / weights.sum(-1).clamp_min(1)
        return pooled.masked_fill(~act_keep, -torch.inf), value
