"""Check the task generators, causal targets and the limit of the raw byte route."""

import numpy as np
import torch

from honex.model import HoneX
from studies import dyck, recall


def test_recall_pairs():
    for delayed in (False, True):
        tokens, targets = recall.words(np.random.default_rng(17), 24, 128, delayed)
        for x, y in zip(tokens.tolist(), targets.tolist(), strict=True):
            table = {}
            for i, (tok, label) in enumerate(zip(x, y, strict=True)):
                key = tok % 5
                if key == 4:
                    np.testing.assert_equal(label, table[tok // 5][0])
                else:
                    np.testing.assert_equal(label, -100)
                    table[key] = (tok // 5, i)
            if delayed:
                np.testing.assert_array_less(table[x[-1] // 5][1], 4)


def test_dyck_oracle():
    for depth in (4, 8, 12, 16):
        x, closes, valid = dyck.words(17, depth, 8)
        for word, expected, ok in zip(x, closes, valid, strict=True):
            stack = []
            prediction = []
            errors = 0
            peak = 0
            for tok in word:
                if tok < 2:
                    stack.append(tok)
                    peak = max(peak, len(stack))
                else:
                    prediction.append(stack.pop())
                    errors += int(prediction[-1] != tok - 2)
            np.testing.assert_array_equal(prediction, expected)
            np.testing.assert_equal(stack, [])
            np.testing.assert_equal(peak, depth)
            np.testing.assert_equal(errors, 1 - ok)


def test_raw_bank_cannot_be_an_unbounded_stack():
    # Both possible outer opening bytes have been overwritten in both banks.
    # The first word is valid and the second has the wrong outer close.
    torch.manual_seed(61)
    x = torch.tensor([[0, 0, 2, 1, 3, 0, 2, 1, 3, 2], [1, 0, 2, 1, 3, 0, 2, 1, 3, 2]])
    y = HoneX(24, 32)(x)
    torch.testing.assert_close(y[0, -2:], y[1, -2:], rtol=0, atol=0)
