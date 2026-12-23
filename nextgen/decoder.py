"""Non-causal refinement of all legal actions against visible state tokens."""
from torch import nn
from torch.nn import functional as F


class ActionDecoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        hidden = 32 * ((8 * width + 95) // 96)
        self.action_norm = nn.RMSNorm(width)
        self.state_norm = nn.RMSNorm(width)
        self.query = nn.Linear(width, width, bias=False)
        self.key_value = nn.Linear(width, 2 * width, bias=False)
        self.query_norm = nn.RMSNorm(width // heads)
        self.key_norm = nn.RMSNorm(width // heads)
        self.project = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.RMSNorm(width)
        self.gate_up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.down.weight)

    def split_heads(self, tensor):
        return tensor.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, actions, state, keep):
        query = self.split_heads(self.query(self.action_norm(actions)))
        key, value = self.key_value(self.state_norm(state)).chunk(2, dim=-1)
        context = F.scaled_dot_product_attention(
            self.query_norm(query), self.key_norm(self.split_heads(key)),
            self.split_heads(value), attn_mask=keep[:, None, None, :])
        actions = actions + self.project(context.transpose(1, 2).flatten(2))
        gate, up = self.gate_up(self.ff_norm(actions)).chunk(2, dim=-1)
        return actions + self.down(F.silu(gate) * up)
