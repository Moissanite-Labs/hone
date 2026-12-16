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


@torch.inference_mode()
def test_minimal_universal_reset():
    from honex.stream import Stream

    word = b"ABCDEFGIL"
    np.testing.assert_equal([x % 5 for x in word], [0, 1, 2, 3, 4, 0, 1, 3, 1])
    np.testing.assert_equal(
        [(x ^ (x >> 4)) % 9 for x in word], [6, 7, 8, 1, 2, 3, 4, 5, 0]
    )
    # At most one of nine addresses can be written per step. Leave a different
    # value at address zero until the ninth write, including the valid byte 0.
    keys = [x for x in range(256) if (x ^ (x >> 4)) % 9 == 0][:4]
    ids = torch.tensor([[x, *word] for x in keys])
    for persistent in (False, True):
        torch.manual_seed(17)
        model = HoneX(24, 48, persistent=persistent)
        decoder = Stream(model)
        state = decoder.initial_state(4)
        for step, token in enumerate(ids.T):
            logits, state = decoder(token, state)
            expected = 4 if persistent or step < 9 else 1
            np.testing.assert_equal(len(state.unique(dim=0)), expected)
        torch.testing.assert_close(logits, model(ids)[:, -1], atol=0, rtol=0)
        np.testing.assert_equal(len(logits.unique(dim=0)), 4 if persistent else 1)


def test_noncoalescence_and_chunk_composition():
    from honex.routing import advance

    # The first pair has equal sums, the second shares all anchors. Include NUL
    # and 255 and split before the anchors fill to exercise both write guards.
    prefix = torch.tensor(
        [[0, 255, 2, 3, 4, 5], [255, 0, 2, 3, 4, 5], [0, 255, 2, 3, 4, 6]]
    )
    initial = torch.zeros(3, 24, dtype=torch.uint8)
    _, state = advance(prefix[:, :2], initial)
    _, state = advance(prefix[:, 2:], state)
    torch.testing.assert_close(state, advance(prefix, initial)[1])
    attack = torch.tensor(list(b"ABCDEFGIL" * 7 + b"\xff")).expand(3, -1)
    for i in range(64):
        _, state = advance(attack[:, i : i + 1], state)
        torch.testing.assert_close(state[:, 16:21].long(), prefix[:, :5])
        np.testing.assert_equal(len(state.unique(dim=0)), 3)
    torch.testing.assert_close(
        state, advance(torch.cat((prefix, attack), 1), initial)[1]
    )

    # Exhaust all 65,536 (sum, next byte) edges of the reversible component.
    states = torch.zeros(256 * 256, 24, dtype=torch.uint8)
    states[:, 23] = torch.arange(256).repeat(256)
    ids = torch.arange(256).repeat_interleave(256).view(-1, 1)
    _, result = advance(ids, states)
    sums = result[:, 23].view(256, 256).sort(1).values
    torch.testing.assert_close(
        sums, torch.arange(256, dtype=torch.uint8).expand_as(sums)
    )


@torch.no_grad()
def test_paired_queries_and_last_step_reader():
    from honex.packed import pack, unpack
    from studies.persistent import Reader, attacks, messages, routes

    torch.manual_seed(103)
    rng = np.random.default_rng(17)
    code = rng.permutation(256)
    inv = torch.from_numpy(code.argsort())
    x, y = messages(rng, code, 3, 128)
    for name, trial in attacks(rng, code, x):
        records = inv[trial[:, :5]]
        query = inv[trial[:, -1:]] - 20
        torch.testing.assert_close(records[records // 4 == query] % 4, y)
        torch.testing.assert_close(
            y.view(-1, 4).sort(1).values, torch.arange(4).expand(3, 4)
        )
        tail = trial[:, 5:].view(3, 4, -1)
        torch.testing.assert_close(tail, tail[:, :1].expand_as(tail))
        slots = dict(routes(trial))
        if name in ("reset", "permuted"):
            for group in slots["hx03"].split(4):
                np.testing.assert_equal(len(group.unique(dim=0)), 1)
        for group in slots["hx04"].split(4):
            np.testing.assert_equal(len(group.unique(dim=0)), 4)
        for key in ("hx03", "hx04"):
            model = Reader(24, 48, persistent=key == "hx04")
            reference = unpack(pack(model))(trial)[:, -1]
            torch.testing.assert_close(model(slots[key]), reference, atol=0, rtol=0)


def test_equal_sum_collision_outside_header():
    # Two substitutions can cancel after the immutable header.
    from honex.routing import advance

    pair = torch.tensor([list(b"start" + s + b"ABCDEFGIL") for s in (b"AB", b"BA")])
    _, states = advance(pair, torch.zeros(2, 24, dtype=torch.uint8))
    torch.testing.assert_close(states[0], states[1])
