import unittest

import numpy as np
import torch
from scipy.sparse import csr_matrix

from micoformer.data.corruption import deterministic_negative_ids
from micoformer.next.batches import plan
from micoformer.next.data import collator, sample_from_row
from micoformer.next.inputs192 import STREAMS, fingerprint
from micoformer.next.runtime import BatchSource
from micoformer.next.model import PMA, fixed_log, row_mean
from micoformer.next.training import adamw, learning_rate


class NextTests(unittest.TestCase):
    def test_shared_edge_mass_round_trip(self):
        source = BatchSource.__new__(BatchSource)
        source.observed = np.arange(2, 10)
        source.tree = csr_matrix(np.eye(8))
        row = csr_matrix([[1., 3., 4., 0., 2., 0., 0., 0.]])
        source.dataset = [sample_from_row(row, i) for i in range(3)]
        groups = np.array([[2, 0], [1, -1]])
        for split, epoch in (("train", 5), ("valid", 0)):
            build = collator(source.observed, source.tree, stream=STREAMS[split], epoch=epoch)
            rng = torch.get_rng_state()
            batches = list(source._load(groups, split, epoch))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for group, batch in zip(groups, batches, strict=True):
                expected = build([source.dataset[i] for i in group if i >= 0])
                self.assertEqual(fingerprint(batch), fingerprint(expected))
                mass = batch["edge_mass"]
                self.assertIsInstance(mass, np.ndarray)
                self.assertEqual(mass.dtype, np.float32)
                self.assertEqual(isinstance(mass.base, torch.Tensor) and mass.base.is_shared(),
                                 split == "train")

    def test_batch_union_and_fallback(self):
        # IDs 0/1 保留。前两行共有属 2，未截断的属 4 同样要从行 0 排除。
        ids = np.array([[2, 3], [2, 5]])
        mask = np.array([[True, False], [True, True]])
        support = [np.array([0, 1, 2]), np.array([0, 3])]
        observed = np.arange(2, 8)
        rows = np.array([17, 29])
        settings = dict(seed=42, stream=1, epoch=0)
        neg = deterministic_negative_ids(ids, mask, support, observed, rows, **settings)
        np.testing.assert_array_equal(neg[0], [5, 0])
        self.assertEqual(set(neg[1]), {3, 4})
        # 单行尾批必须回退到训练词表，仍排除自身完整支持集。
        neg = deterministic_negative_ids(ids[:1], mask[:1], support[:1],
                                         observed, rows[:1], **settings)
        self.assertIn(neg[0, 0], {5, 6, 7})
        self.assertEqual(neg[0, 1], 0)

    def test_pma_visible_priors(self):
        raw = torch.tensor([[1., 9999., 7., 0.], [1., 0., 0., 0.]])
        excluded = torch.tensor([[False, False, True, True], [False, True, True, True]])
        tokens = torch.randn(2, 4, 8)
        base = PMA(8, 2, 12, prior="base")
        self.assertTrue(torch.equal(base(tokens, excluded), base(tokens, excluded, raw)))
        for kind in ("fixed", "detect"):
            pma = PMA(8, 2, 12, prior=kind)
            pma.load_state_dict(base.state_dict(), strict=True)
            with self.assertRaises(ValueError):
                pma(tokens, excluded)
            mask = pma.attention_mask(excluded, raw)
            p = torch.tensor([0.0001, 0.9999], dtype=torch.float64)
            weights = torch.log1p(10000 * p) if kind == "fixed" else 1 - (1 - p) ** 3000
            torch.testing.assert_close(mask[0, :2].exp(), weights.float())
            self.assertTrue(torch.isneginf(mask[excluded]).all())
            self.assertTrue(torch.isfinite(mask[~excluded]).all())
            result = pma(tokens, excluded, raw)
            torch.testing.assert_close(result, base(tokens, mask))
            torch.testing.assert_close(result, pma(tokens, excluded, raw.masked_fill(excluded, 9e6)))
            torch.testing.assert_close(result, pma(tokens, excluded, raw * 3))
            result.square().mean().backward()
            self.assertTrue(all(torch.isfinite(x.grad).all() for x in pma.parameters()))
        with self.assertRaises(ValueError):
            PMA(8, 2, 12, prior="bad")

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
        p = PMA(16, 4, 32, prior="base").eval()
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
