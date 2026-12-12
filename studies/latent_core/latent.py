"""Continuous trajectories. Only the terminal readout has vocabulary logits."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .tasks import CLASSES, SLOTS, Batch

CODE = 32
GRU_INPUT = 40
GRU_WIDTH = 80
INNER = 184
OP_OFFSET = {"A": 0, "B": 8, "C": 10}


def word_codes() -> Tensor:
    """Orthogonal sign codes, shared by both latent training objectives."""
    return torch.tensor([
        [1., 1., 1., 1.], [1., -1., 1., -1.],
        [1., 1., -1., -1.], [1., -1., -1., 1.],
    ]).repeat(1, CODE // CLASSES)


class Latent(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.register_buffer("codes", word_codes())
        self.answer = nn.Linear(width, CLASSES)

    def forward(self, task: str, batch: Batch) -> Tensor:
        return self.answer(self.trajectory(task, batch)[:, -1])

    def loss(self, task: str, batch: Batch, trace: Tensor, copies: Tensor) -> Tensor:
        states = self.trajectory(task, batch)
        logits = self.answer(states[:, -1])
        alignment = F.mse_loss(states[:, :, :CODE], self.codes[trace])
        return F.cross_entropy(logits, trace[:, -1]) + alignment


class Recurrent(Latent):
    """Read records, start word and instructions in a single GRU stream."""

    def __init__(self):
        super().__init__(GRU_WIDTH)
        self.keys = nn.Embedding(SLOTS + 1, GRU_INPUT)
        self.values = nn.Embedding(CLASSES, GRU_INPUT)
        self.start = nn.Embedding(CLASSES, GRU_INPUT)
        self.ops = nn.Embedding(12, GRU_INPUT)
        self.gru = nn.GRU(GRU_INPUT, GRU_WIDTH, batch_first=True)

    def trajectory(self, task: str, batch: Batch) -> Tensor:
        keys, values, start, ops = batch
        # Stack addresses are implicit in stream order.
        if task == "C":
            keys = torch.full_like(keys, SLOTS)
        facts = self.keys(keys) + self.values(values)
        stream = torch.cat((facts, self.start(start)[:, None],
                            self.ops(ops + OP_OFFSET[task])), dim=1)
        states, _ = self.gru(stream)
        return states[:, -ops.size(1):]


class Persistent(Latent):
    """A first-write associative store and a shared, learned latent transition."""

    def __init__(self):
        super().__init__(CODE)
        self.register_buffer("addresses", torch.arange(SLOTS))
        self.register_buffer("node_keys", self.codes.repeat(2, 1).T.contiguous())
        self.mode = nn.Embedding(3, CODE)
        self.cell = nn.Sequential(
            nn.Linear(4 * CODE, INNER), nn.ReLU(), nn.Linear(INNER, CODE), nn.Tanh()
        )

    def bind(self, keys: Tensor, values: Tensor) -> Tensor:
        """First equal key wins. The last candidate is a fixed empty record."""
        matches = keys[:, None, :] == self.addresses[:, None]
        # argmax resolves ties to the left. Appending records cannot move
        # an existing match, even when every suffix key collides.
        first = F.pad(matches.to(torch.int32), (0, 1), value=1).argmax(-1)
        words = F.pad(values, (0, 1)).gather(1, first)
        return self.codes[words].masked_fill((first == keys.size(1))[:, :, None], 0.)

    def trajectory(self, task: str, batch: Batch) -> Tensor:
        keys, values, start, ops = batch
        bank = self.bind(keys, values)
        state = self.codes[start]
        depth = ops.size(1)
        if task == "B":
            # Restrict the content lookup to outgoing edges of this color.
            other = ops[:, :, None] != (self.addresses // CLASSES)
            modes = torch.full_like(ops, 2)
        else:
            if task == "A":
                query = ops
                modes = torch.ones_like(ops)
            else:
                query = torch.arange(depth - 1, -1, -1)[None, :]
                modes = ops
            # A missing address gives a zero read. No wraparound or reread.
            hits = (query[:, :, None] == self.addresses).to(bank.dtype)
            reads = hits @ bank
        control = self.mode(modes)
        history = []
        for i in range(depth):
            if task == "B":
                scores = (state @ self.node_keys) * 0.25
                weights = scores.masked_fill(other[:, i], -torch.inf).softmax(-1)
                read = (weights[:, None] @ bank).squeeze(1)
            else:
                read = reads[:, i]
            features = torch.cat((state, read, state * read, control[:, i]), dim=-1)
            state = self.cell(features)
            history.append(state)
        return torch.stack(history, dim=1)
