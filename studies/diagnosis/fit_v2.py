"""Recreate the v2 dynamic reference from the same byte windows used for v3."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from honex.cpu import mix
from honex.model import HoneX, integer
from studies.corpus import sha
from studies.fit import train


class DynamicV2(torch.nn.Module):
    def __init__(self, d, width):
        super().__init__()
        # Share initialisation and registration order, but keep the distinct
        # v2 grids and dynamic routes out of the v3 deployment API.
        base = HoneX(d, width)
        self.e, self.gate = base.e, base.gate
        self.layers, self.out = base.layers, base.out

    def forward(self, ids):
        banks = mix(
            ids, integer(self.e * 32), integer(self.gate * 128), stationary=False
        )
        z = 0
        for bank, layer in zip(banks, self.layers):
            z = integer(z + bank / 128)
            up = integer(layer.up.weight * 128)
            down = integer(layer.down.weight * 128)
            h = F.relu(integer(F.linear(z, up) / 128))
            z = integer(z + F.linear(h, down) / 128)
            a, b, c = integer(layer.r * 8, 1).unbind()
            zeros = torch.zeros_like(a)
            edges = torch.cat(
                [torch.cat(pair, 1) for pair in ((zeros, zeros), (a, zeros), (b, c))]
            )
            base = z + integer(layer.br * 32)
            # Keep v2's synchronous backward graph as well as its forward fixed point.
            for _ in range(3):
                z = integer(base + F.linear(z[..., : edges.shape[1]], edges) / 64)
        return F.linear(z, integer(self.out.weight * 128)) / 4096


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--task", choices=("text", "code"), nargs="+", default=("text", "code")
    )
    parser.add_argument("--seed", type=int, nargs="+", default=(17, 61, 103))
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed in args.seed:
        for task in args.task:
            torch.manual_seed(seed)
            model = DynamicV2(d=120, width=688)
            starts = train(model, task, seed)
            blob = b"".join(
                p.detach().numpy().astype("<f4").tobytes() for p in model.parameters()
            )
            (args.directory / f"{task}-h-{seed}.f32").write_bytes(blob)
            print(task, seed, starts, sha(blob), flush=True)


if __name__ == "__main__":
    main()
