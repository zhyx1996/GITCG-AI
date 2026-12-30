"""Legacy experiment: fuse a candidate move with its predicted change in state."""
import torch
from torch import nn
from .v3 import FORECAST_SIZE, HORIZONS
from .v32 import V32Policy


class Fusion(nn.Module):
    def __init__(self, width, hidden=64):
        super().__init__()
        self.context = nn.Sequential(nn.RMSNorm(width), nn.Linear(width, hidden))
        self.change = nn.Sequential(nn.RMSNorm(width), nn.Linear(width, hidden))
        self.move = nn.Sequential(nn.RMSNorm(width), nn.Linear(width, hidden))
        self.events = nn.Linear(FORECAST_SIZE + len(HORIZONS) + 1, hidden)
        self.out = nn.Linear(hidden, 1, bias=False)
        nn.init.zeros_(self.out.weight)
        self.enabled = True

    def forward(self, actions, state, future, features, value, uncertainty):
        # The residual trains its projections and action representation only.
        board = state[:, :1].detach()
        delta = self.change(future.detach() - board)
        predicted = self.events(torch.cat((features, value, uncertainty), -1).detach())
        gate = torch.sigmoid(self.move(actions) + self.context(board))
        return self.out(gate * torch.tanh(delta + predicted)).squeeze(-1)


class LegacyFusionPolicy(V32Policy):
    def __init__(self):
        super().__init__()
        self.dynamics.fusion = Fusion(self.cfg.width)

    def inherit(self, state):
        extra = {k:v for k,v in self.state_dict().items() if k.startswith("dynamics.fusion.")}
        if extra.keys() & state.keys():
            raise ValueError("Expected V3.2 parent")
        self.load_state_dict({**state, **extra}, strict=True)
