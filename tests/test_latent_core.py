"""Small independent oracles, architectural contracts and decoder checks."""

import unittest

import torch

from studies.latent_core.latent import Persistent
from studies.latent_core.tasks import Batch, CLASSES, SLOTS, TASKS, sample
from studies.latent_core.train import ARMS, configure


def draw(task, depth=4, burst=0):
    return sample(task, depth, 12, torch.Generator().manual_seed(78), burst)


class LatentCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure()

    def setUp(self):
        torch.random.default_generator.manual_seed(91)

    def test_oracles(self):
        for task in TASKS:
            for depth in (2, 8, 16, 32, 64):
                batch, target = draw(task, depth, 64 if task == "A" else 0)
                for keys, words, state, ops, trace in zip(*batch, target):
                    first = {}
                    for k, v in zip(keys.tolist(), words.tolist()):
                        first.setdefault(k, v)
                    state = state.item()
                    for i, op in enumerate(ops.tolist()):
                        if task == "A":
                            state ^= first[op]
                        elif task == "B":
                            state = first[CLASSES * op + state]
                        elif op:
                            state ^= first[depth - 1 - i]
                        self.assertEqual(state, trace[i].item())

    def test_adversarial_suffix_preserves_each_slot_and_prediction(self):
        model = Persistent()
        clean, trace = draw("A")
        for length in (1, 64, 257):
            attacked, y = draw("A", burst=length)
            self.assertTrue(torch.equal(trace, y))
            self.assertTrue(torch.equal(clean.ops, attacked.ops))
            self.assertTrue(torch.equal(clean.keys[:, 0], clean.ops[:, 0]))
            self.assertTrue(torch.all(clean.values[:, 0] != attacked.values[:, -1]))
            self.assertTrue(torch.equal(model.bind(*clean[:2]), model.bind(*attacked[:2])))
            self.assertTrue(torch.equal(model("A", clean), model("A", attacked)))

    def test_first_match_for_partial_and_reordered_stores(self):
        model = Persistent()
        keys = torch.tensor([[6, 0, 6, 5]])
        values = torch.tensor([[0, 2, 3, 1]])
        bank = model.bind(keys, values)[0]
        self.assertTrue(torch.equal(bank[[6, 0, 5]], model.codes[[0, 2, 1]]))
        self.assertEqual(bank[1].count_nonzero().item(), 0)
        # Swap two noncolliding records, then append an attack on every key.
        order = torch.tensor([1, 0, 2, 3])
        whole = model.bind(torch.cat((keys[:, order], model.addresses[None]), 1),
                           torch.cat((values[:, order], torch.full((1, SLOTS), 3)), 1))
        self.assertTrue(torch.equal(whole[0, [6, 0, 5]], bank[[6, 0, 5]]))

    def test_boundary_collision_requires_distinct_answers(self):
        model = Persistent()
        for d in (SLOTS, SLOTS + 1):
            keys = torch.arange(d).expand(2, -1)
            words = torch.zeros_like(keys)
            words[1, -1] = 1
            ops = torch.zeros_like(keys)
            ops[:, 0] = 1
            batch = Batch(keys, words, torch.zeros(2, dtype=torch.long), ops)
            answer = (words.flip(1) * ops).sum(1)
            self.assertEqual(answer.tolist(), [0, 1])
            left, right = model.bind(keys, words)
            self.assertEqual(torch.equal(left, right), d > SLOTS)
            if d > SLOTS:
                a, b = model("C", batch)
                self.assertTrue(torch.equal(a, b))

    def test_matched_and_trainable(self):
        counts = []
        for constructor in ARMS.values():
            model = constructor()
            counts.append(sum(p.numel() for p in model.parameters()))
            for task in TASKS:
                batch, trace = draw(task)
                loss = model.loss(task, batch, trace, batch.values)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
        self.assertLessEqual(max(counts), min(counts) * 1.05)
        self.assertGreaterEqual(min(counts), 25000)

    def test_one_terminal_latent_projection(self):
        for arm in ("slots", "gru", "hybrid"):
            model = ARMS[arm]()
            seen = []
            model.answer.register_forward_hook(lambda m, x, y: seen.append(y.shape))
            batch, _ = draw("B", 16)
            model("B", batch)
            self.assertEqual(seen, [(12, CLASSES)])

    @torch.no_grad()
    def test_greedy_cache_matches_full_prefix(self):
        model = ARMS["cot"]()
        for task, burst in (("A", 0), ("B", 0), ("C", 0), ("C", 64)):
            batch, _ = draw(task, burst=burst)
            records, steps, bias = model.layout(task, batch)
            facts = records + model.values(batch.values)
            if task == "C":
                tape = model.copy_logits(facts, bias).argmax(-1)
                facts = records + model.values(tape)
            prefix = facts
            previous = batch.start
            for step in steps.unbind(1):
                new = (step + model.previous(previous))[:, None]
                prefix = torch.cat((prefix, new), dim=1)
                size = prefix.size(1)
                hidden, _ = model.decode(prefix, bias[..., :size, :size])
                expected = model.head(hidden[:, -1])
                previous = expected.argmax(-1)
            torch.testing.assert_close(expected, model(task, batch), rtol=1e-5, atol=1e-6)

    def test_causal_teacher_forcing(self):
        model = ARMS["cot"]()
        batch, trace = draw("B")
        records, steps, bias = model.layout("B", batch)
        facts = records + model.values(batch.values)
        x = torch.cat((facts, steps + model.previous(trace)), dim=1)
        before, _ = model.decode(x, bias)
        x[:, -1] *= -1
        after, _ = model.decode(x, bias)
        self.assertTrue(torch.equal(before[:, :-1], after[:, :-1]))
