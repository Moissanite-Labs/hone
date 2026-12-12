"""Check protection, LIFO behavior, learned routing and parity of the controls."""

import unittest
from unittest.mock import patch

import torch

from studies.latent_core.latent import Hybrid, Persistent, SpillStack
from studies.latent_core.tasks import Batch, SLOTS, sample
from studies.latent_core.train import ARMS, configure


def draw(task, depth, burst=0):
    return sample(task, depth, 6, torch.Generator().manual_seed(29), burst)


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure()

    def setUp(self):
        torch.random.default_generator.manual_seed(17)
        self.model = Hybrid()

    def test_live_window_after_interleaved_pushes_and_pops(self):
        stack = SpillStack()
        pending = []
        for pushes, pops in ((8, 0), (1, 1), (20, 9), (4, 23)):
            for _ in range(pushes):
                frame = torch.rand(3, 32)
                pending.append(frame)
                stack.push(frame)
                self.assertEqual(stack.resident, pending[-SLOTS:])
            for _ in range(pops):
                self.assertIs(stack.pop(), pending.pop())
                self.assertEqual(stack.resident, pending[-SLOTS:])
        self.assertEqual((stack.writes, stack.restores), (25, 25))
        with self.assertRaises(IndexError):
            stack.pop()

    @torch.no_grad()
    def test_bounded_work_never_allocates_a_spill_bank(self):
        with patch("studies.latent_core.latent.SpillStack", side_effect=AssertionError):
            for task, d, burst in (("A", 64, 0), ("A", 64, 64), ("B", 64, 0),
                                   ("C", 8, 0), ("C", 8, 257)):
                batch, _ = draw(task, d, burst)
                _, writes, restores = self.model.rollout(task, batch)
                self.assertEqual((writes, restores), (0, 0))

    @torch.no_grad()
    def test_joint_attack_is_paired_and_changes_every_repeated_value(self):
        for d in (2, 8, 9, 16, 32, 64, 128):
            clean, trace = draw("C", d)
            attacked, target = draw("C", d, 64)
            self.assertTrue(torch.equal(trace, target))
            self.assertTrue(torch.equal(clean.start, attacked.start))
            self.assertTrue(torch.equal(clean.ops, attacked.ops))
            self.assertTrue(torch.equal(clean.values, attacked.values[:, :d]))
            repeated = attacked.keys[:, d:]
            self.assertEqual(repeated.size(1), 64)
            self.assertEqual(repeated[0].unique().numel(), min(64, d))
            original = clean.values.gather(1, repeated)
            self.assertTrue(torch.all(original != attacked.values[:, d:]))
            # Independent LIFO oracle checks every read, even masked ones.
            reads, writes, restores = self.model.stack_reads(*attacked[:2], d)
            self.assertEqual(writes, max(0, d - SLOTS))
            self.assertEqual(writes, restores)
            self.assertTrue(torch.equal(torch.stack(reads, 1), self.model.codes[clean.values.flip(1)]))
            self.assertTrue(torch.equal(self.model("C", clean), self.model("C", attacked)))

    def test_interleaved_collisions_and_forged_addresses(self):
        # First writes can be permuted and mixed with arbitrary duplicates.
        # An absent key must read as zero, even with out-of-range writes.
        keys = torch.tensor([[10, 0, -1, 8, 10, 0, 11, 9, 9, 99]])
        values = torch.tensor([[1, 2, 3, 0, 3, 1, 1, 2, 3, 3]])
        reads, writes, restores = self.model.stack_reads(keys, values, 11)
        self.assertEqual((writes, restores), (3, 3))
        bank = torch.stack(reads, 1).flip(1)[0]
        self.assertTrue(torch.equal(bank[[0, 8, 9, 10]], self.model.codes[[2, 0, 2, 1]]))
        self.assertEqual(bank[1:8].count_nonzero().item(), 0)

    def test_first_collision_is_separated_before_training(self):
        keys = torch.arange(SLOTS + 1).expand(2, -1)
        words = torch.zeros_like(keys)
        words[1, -1] = 1
        masks = torch.zeros_like(keys)
        masks[:, 0] = 1
        batch = Batch(keys, words, torch.zeros(2, dtype=torch.long), masks)
        for model, collide in ((Persistent(), True), (self.model, False)):
            a, b = model("C", batch)
            self.assertEqual(torch.equal(a, b), collide)

    def test_router_receives_gradients_and_no_answer_shortcut(self):
        batch, trace = draw("B", 6)
        self.model.loss("B", batch, trace, batch.values).backward()
        for param in (self.model.node_keys, self.model.answer.weight):
            self.assertGreater(param.grad.abs().sum().item(), 0)
        with torch.no_grad():
            self.model.answer.weight.zero_()
            self.model.answer.bias.zero_()
            stack, _ = draw("C", 16, 64)
            self.assertEqual(self.model("C", stack).count_nonzero().item(), 0)

    def test_transformers_keep_the_original_and_all_other_matches(self):
        batch, _ = draw("C", 9, 64)
        size = batch.keys.size(1)
        for arm in ("direct", "cot"):
            _, _, bias = ARMS[arm]().layout("C", batch)
            for i in range(9):
                matches = batch.keys == 8 - i
                self.assertTrue(torch.equal(bias[:, 0, size+i, :size], 10. * matches))
            self.assertTrue(torch.isneginf(bias[..., 0, 1:]).all())
