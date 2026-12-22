import tempfile
import unittest
from pathlib import Path

import torch

from .policy import Policy


class SplitValueTest(unittest.TestCase):
    def test_split_preserves_outputs_and_updates_critic(self):
        torch.manual_seed(9)
        model = Policy().cpu().eval()
        tokens = torch.randn(2, 9, model.cfg.width)
        keep = torch.tensor([[1, 1, 1, 1, 0, 1, 0, 0, 0],
                             [1, 1, 0, 1, 1, 1, 1, 0, 0]], dtype=torch.bool)
        with torch.no_grad():
            expected_x, expected_value = model.encode(tokens, keep)
        model.split_value()
        with torch.no_grad():
            actual_x, actual_value = model.encode(tokens, keep)
        self.assertTrue(torch.equal(expected_x, actual_x))
        self.assertTrue(torch.equal(expected_value, actual_value))
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-6)
        before = model.critic[0].self_attn.in_proj_weight.detach().clone()
        _, value_for_gradient = model.encode(tokens, keep)
        value_for_gradient.square().mean().backward()
        self.assertIsNotNone(model.critic[0].self_attn.in_proj_weight.grad)
        optimizer.step()
        self.assertFalse(torch.equal(before, model.critic[0].self_attn.in_proj_weight))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "split.pt"
            torch.save(model.state_dict(), path)
            restored = Policy().cpu().eval()
            restored.restore(path)
            self.assertIsNotNone(restored.critic)
            self.assertTrue(torch.equal(model.critic[0].self_attn.in_proj_weight,
                                        restored.critic[0].self_attn.in_proj_weight))


if __name__ == "__main__":
    unittest.main()
