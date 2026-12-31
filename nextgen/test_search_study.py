import unittest
import torch
from .search_study import distillation_loss


class SearchStudyTest(unittest.TestCase):
    def test_paired_worlds(self):
        prior = torch.tensor([0., 0., 0., -torch.inf], requires_grad=True)
        student = prior.detach().clone().requires_grad_()
        indices = torch.tensor([0, 2])
        worlds = torch.tensor([[0., 1.], [.3, .7]])
        loss, target = distillation_loss(student, prior, indices, worlds, regret_weight=.1)
        self.assertGreater(target[2], target[0])
        self.assertEqual(target[1], prior.softmax(0)[1])
        self.assertEqual(target[3], 0.)
        self.assertAlmostEqual(target.sum().item(), 1., places=6)
        loss.backward()
        self.assertIsNone(prior.grad)
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertLess(student.grad[2], 0.)

    def test_invalid_worlds(self):
        prior = torch.zeros(3)
        for indices, worlds in [([0, 0], [[1., 2.]]), ([1, 2], [[1., float("nan")]]),
                                ([0, 2], [[1.]])]:
            with self.assertRaises(ValueError):
                distillation_loss(prior, prior, torch.tensor(indices), torch.tensor(worlds))
