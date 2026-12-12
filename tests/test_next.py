import unittest

import numpy as np
import torch
from scipy.sparse import csr_matrix

from micoformer.next.batches import plan
from micoformer.next.data import sample_from_row
from micoformer.next.model import PMA, fixed_log, row_mean
from micoformer.next.training import adamw, learning_rate


class NextTests(unittest.TestCase):
    def test_closure(self):
        x = torch.tensor([[1., 2., 7., 500.]])
        hide = torch.tensor([[False, False, True, True]])
        y = fixed_log(x, hide)
        self.assertTrue(torch.allclose(y, torch.log1p(torch.tensor([[1., 2., 0., 0.]])*10000/3)))
        x[0, 2] = 100
        self.assertTrue(torch.equal(y, fixed_log(x, hide)))
        self.assertFalse(torch.equal(y, fixed_log(x, torch.tensor([[False, False, False, True]]))))

    def test_full_support(self):
        r = sample_from_row(csr_matrix(np.ones((1, 520))), 42)
        self.assertEqual(len(r['full_indices']), 520)
        self.assertEqual(len(r['full_relative']), 520)
        np.testing.assert_array_equal(r['genus_ids'], np.arange(2, 514))

    def test_pool(self):
        p = PMA(16, 4, 32).eval()
        x = torch.randn(3, 5, 16)
        mask = torch.tensor([[False, True, False, False, True]] * 3)
        a = p(x, mask)
        x[mask] += 100
        torch.testing.assert_close(a, p(x, mask))
        torch.testing.assert_close(a, p(x.flip(1), mask.flip(1)))

    def test_row_average(self):
        val = torch.tensor([1., 1., 7.])
        self.assertEqual(row_mean(val, torch.tensor([0, 0, 1]), torch.tensor([2, 1])).item(), 4.)

    def test_schedule(self):
        self.assertAlmostEqual(learning_rate(19999, 10039), .00015)
        self.assertAlmostEqual(learning_rate(40000, 10039, branch_start=40000), .00015)
        self.assertAlmostEqual(learning_rate(40000+20*10039-1, 10039, branch_start=40000), .000001)
        self.assertAlmostEqual(learning_rate(40000+20*10039-1, 10039), .00015)

    def test_decay(self):
        module = torch.nn.Module()
        module.pma = PMA(16, 4, 32)
        opt = adamw(module)
        decay = {id(p) for p in opt.param_groups[0]["params"]}
        self.assertNotIn(id(module.pma.seed), decay)
        self.assertIn(id(module.pma.attention.in_proj_weight), decay)
        self.assertNotIn(id(module.pma.ffn[0].weight), decay)

    def test_gold(self):
        rows = np.arange(1030)
        args = (rows, rows % 512 + 1, np.repeat([0, -1, 1], [640, 70, 320]))
        a, g = plan(*args)
        np.testing.assert_array_equal(np.sort(a[a >= 0]), rows)
        self.assertEqual(sum(g >= 0), 3)
        self.assertTrue((args[2][a[g >= 0]] == g[g >= 0, None]).all())
        self.assertFalse(np.array_equal(a, plan(*args, epoch=1)[0]))
        np.testing.assert_array_equal(plan(*args, validation=True)[0],
                                      plan(*args, validation=True, epoch=4)[0])


if __name__ == "__main__":
    unittest.main()
