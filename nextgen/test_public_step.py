import unittest
import torch
from .preview import project, label
from .v33 import V33Policy


class PublicStepTest(unittest.TestCase):
    def test_visible_events(self):
        chars = [dict(id=slot+1, energy=2) for slot in range(6)]
        events = [dict(damage=dict(target_id=4, old_health=4, reaction_type=1)),
                  dict(modify_entity_var=dict(entity_id=4, variable_name="alive")),
                  dict(modify_entity_var=dict(entity_id=1, variable_name="energy")),
                  dict(switch_active=dict(character_id=3))]
        self.assertEqual(project(events, chars), label(events, chars))
        for unknown in ([], events + [dict(preview_hint={})], [dict(damage=dict(target_id=50))]):
            self.assertIsNone(project(unknown, chars))

    def test_checkpoint(self):
        model = V33Policy()
        old = model.state_dict()
        model.enable_public_step()
        model.load_state_dict(old)
        self.assertEqual(model.step_projection.count_nonzero(), 0)
        with torch.no_grad():
            model.step_projection[0, 1] = 1
        restored = V33Policy()
        restored.load_state_dict(model.state_dict())
        self.assertTrue(torch.equal(restored.step_projection, model.step_projection))
