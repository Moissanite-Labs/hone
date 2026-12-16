"""Fit equal-parameter readers and challenge them with matched, unseen byte suffixes."""

import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from honex.model import HoneX
from honex.packed import pack, unpack
from honex.routing import _table, addresses, advance

RESET = list(b"ABCDEFGIL")
ARMS = ("hx03", "fifo", "ema", "hx04")
SEEDS = (17, 61, 103)


def messages(rng, code, groups, length):
    """Each quartet shares all bytes except the answer-bearing record."""
    keys = rng.random((groups, 5)).argsort(1)
    query = rng.integers(5, size=(groups, 1))
    values = rng.integers(4, size=keys.shape)
    x = rng.integers(256, size=(groups, length), dtype=np.uint8)
    x[:, :5] = code[4 * keys + values]
    x[:, -1] = code[20 + query[:, 0]]
    x = x.repeat(4, 0)
    y = rng.random((groups, 4)).argsort(1).ravel()
    x[np.arange(len(y)), (keys == query).argmax(1).repeat(4)] = code[
        4 * query.ravel().repeat(4) + y
    ]
    return torch.from_numpy(x).long(), torch.from_numpy(y)


def attacks(rng, code, ids):
    yield "random", ids
    x = ids.clone()
    x[:, -10:-1] = torch.tensor(RESET)
    yield "reset", x
    # Keep the entire distractor, including forged records, paired within quartets.
    n = len(ids) // 4
    permuted = np.array([rng.permutation(RESET) for _ in range(n)])
    x = ids.clone()
    x[:, -10:-1] = torch.from_numpy(permuted.repeat(4, 0))
    yield "permuted", x
    x = ids.clone()
    decoys = rng.choice(code[:25], size=(n, 64))
    x[:, -65:-1] = torch.from_numpy(decoys.repeat(4, 0))
    yield "decoys", x


def routes(ids):
    """Last position only. Every stage starts afresh at each byte."""
    empty = torch.zeros((len(ids), 24), dtype=torch.uint8)
    yield "hx04", advance(ids, empty)[0]
    padded = F.pad(ids, (1, 0), value=256)
    banks = [padded.gather(1, addresses(ids, i)[:, -1] + 1) for i in (0, 1)]
    yield "hx03", torch.cat(banks, 1)
    # Keep the newest 24 bytes and give the four newest a second gate.
    window = F.pad(ids.flip(1)[:, :24], (0, max(0, 24 - ids.size(1))), value=256)
    yield "fifo", torch.cat((window[:, :12], window[:, :4], window[:, 12:]), 1)


class Reader(HoneX):
    """Same weights, stages and byte readout. Skip products before the query."""

    def mix(self, slots, e, gate):
        byte = torch.arange(256)
        out = []
        for i, (values, g) in enumerate(
            zip(slots.split((12, 16), 1), gate.split((12, 16)))
        ):
            table = _table(e, g, i, byte)
            out.append(table[torch.arange(len(g)), values].sum(1))
        return out


class EMA(nn.Module):
    """Six FP32 exponential averages, followed by a query-conditioned MLP."""

    def __init__(self):
        super().__init__()
        self.value = nn.Embedding(256, 6)
        self.query = nn.Embedding(256, 20)
        self.net = nn.Sequential(
            nn.Linear(26, 124),
            nn.ReLU(),
            nn.Linear(124, 88),
            nn.ReLU(),
            nn.Linear(88, 4),
        )

    def forward(self, ids):
        # Evaluate h <- decay*h + (1-decay)*embedding[byte] in closed form.
        # Normalise by the stationary standard deviation for unit-variance input.
        decay = 0.5 ** (1 / torch.tensor([1, 4, 16, 64, 512, 4096]))
        powers = decay[:, None] ** torch.arange(ids.size(1) - 2, -1, -1)
        counts = torch.zeros(len(ids), 6, 256).scatter_add_(
            2, ids[:, None, :-1].expand(-1, 6, -1), powers.expand(len(ids), -1, -1)
        )
        state = (counts * self.value.weight.T).sum(2) * (1 - decay.square()).sqrt()
        return self.net(torch.cat((state, self.query(ids[:, -1])), 1))


def fit(seed, code, steps=800):
    nets = {}
    for arm in ARMS:
        torch.manual_seed(seed)
        nets[arm] = EMA() if arm == "ema" else Reader(24, 48, persistent=arm == "hx04")
    counts = {sum(p.numel() for p in net.parameters()) for net in nets.values()}
    if counts != {21360}:
        raise ValueError(f"unequal parameter budgets {counts}")
    rng = np.random.default_rng(seed + 1000)
    opt = torch.optim.AdamW(
        [p for net in nets.values() for p in net.parameters()], lr=0.006
    )
    for step in range(steps):
        # Short, undistracted queries check that controls can learn the code.
        length = 6 if step % 4 == 0 else int(rng.integers(24, 97))
        x, y = messages(rng, code, 16, length)
        opt.zero_grad(set_to_none=True)
        for name, batch in [*routes(x), ("ema", x)]:
            loss = F.cross_entropy(nets[name](batch)[:, :4], y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                nets[name].parameters(), 1, error_if_nonfinite=True
            )
        opt.step()
    return nets


@torch.no_grad()
def predict(nets, ids):
    preds = {arm: [] for arm in ARMS}
    for x in ids.split(32):
        for name, batch in [*routes(x), ("ema", x)]:
            logits = nets[name](batch)[:, :4]
            preds[name].append(logits.argmax(1))
    return torch.stack([torch.cat(preds[k]) for k in ARMS])


def run(seed, steps=800, groups=250, lengths=(6, 128, 4096)):
    code = np.random.default_rng(seed).permutation(256)
    nets = fit(seed, code, steps=steps)
    rng = np.random.default_rng(seed + 2000)
    for length in lengths:
        x, y = messages(rng, code, groups, length)
        null = y[torch.from_numpy(rng.permutation(len(y)))]
        errors = []
        for attack, trial in [("clean", x)] if length == 6 else attacks(rng, code, x):
            pred = predict(nets, trial)
            if attack == "random":
                # Verify the shortcut against real packed checkpoints at both delays.
                for arm in ("hx03", "hx04"):
                    net = unpack(pack(nets[arm]))
                    with torch.no_grad():
                        actual = net(trial[:4])[:, -1, :4].argmax(1)
                    torch.testing.assert_close(pred[ARMS.index(arm), :4], actual)
            errors.append(pred != y)
            yield {
                "seed": seed,
                "length": length,
                "attack": attack,
                "n": len(y),
                "correct": (pred == y).sum(1).tolist(),
                "shuffled": (pred == null).sum(1).tolist(),
            }
        if length > 6:
            robust = (~torch.stack(errors).any(0)).sum(1)
            yield {
                "seed": seed,
                "length": length,
                "attack": "all",
                "n": len(y),
                "correct": robust.tolist(),
            }


def check_gate_row(row):
    """Evaluate a single result row against the HX04 recall thresholds."""
    n = row["n"]
    correct = row["correct"]
    if n <= 0 or len(correct) != len(ARMS) or any(not (0 <= c <= n) for c in correct):
        return False
    if row["attack"] == "all":
        *_, retained = correct
        return 10 * retained >= 9 * n
    if row["length"] > 6:
        *controls, retained = correct
        return 10 * (retained - max(controls)) >= n
    return True


def text_scores():
    """Optional small-model check on the hashed Shakespeare split."""
    from studies.fit import score, train

    for seed in SEEDS:
        starts, bpb = [], []
        for persistent in (False, True):
            torch.manual_seed(seed)
            model = HoneX(24, 48, persistent=persistent)
            starts.append(train(model, "text", seed))
            restored = unpack(pack(model))
            value, targets = score(restored, "text", "test", model.eval())
            bpb.append(value)
        if starts[0] != starts[1]:
            raise ValueError("unpaired text windows")
        yield {
            "seed": seed,
            "targets": targets,
            "hx03": bpb[0],
            "hx04": bpb[1],
            "delta": bpb[1] - bpb[0],
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--text", action="store_true", help="run the paired text check instead"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(SEEDS), help="random seeds to run"
    )
    parser.add_argument(
        "--steps", type=int, default=800, help="training steps per seed"
    )
    parser.add_argument(
        "--groups", type=int, default=250, help="quartet groups per evaluation length"
    )
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[6, 128, 4096],
        help="evaluation sequence lengths",
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.text:
        for row in text_scores():
            print(json.dumps(row), flush=True)
        return 0
    print(json.dumps({"arms": list(ARMS), "parameters": 21360}), flush=True)
    passed = True
    checked_robust = False
    checked_attack = False
    for seed in args.seeds:
        for row in run(seed, steps=args.steps, groups=args.groups, lengths=tuple(args.lengths)):
            print(json.dumps(row), flush=True)
            if row["attack"] == "all":
                checked_robust = True
                passed &= check_gate_row(row)
            elif row["length"] > 6:
                checked_attack = True
                passed &= check_gate_row(row)
    passed &= checked_robust and checked_attack
    print(json.dumps({"recall_gate": "WIN" if passed else "OBSTRUCTION"}), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
