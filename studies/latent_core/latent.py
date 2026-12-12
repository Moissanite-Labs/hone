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

    def register_reads(self, keys: Tensor, values: Tensor, query: Tensor) -> Tensor:
        bank = self.bind(keys, values)
        # A missing address gives a zero read. No wraparound or reread.
        hits = (query[:, :, None] == self.addresses).to(bank.dtype)
        return hits @ bank

    def stack_reads(self, keys: Tensor, values: Tensor, depth: int):
        query = torch.arange(depth - 1, -1, -1)[None, :]
        return self.register_reads(keys, values, query).unbind(1), 0, 0

    def graph_inputs(self, bank: Tensor, ops: Tensor):
        other = ops[:, :, None] != (self.addresses // CLASSES)
        return other.unbind(1)

    def graph_read(self, state: Tensor, bank: Tensor, other: Tensor) -> Tensor:
        scores = (state @ self.node_keys) * 0.25
        weights = scores.masked_fill(other, -torch.inf).softmax(-1)
        return (weights[:, None] @ bank).squeeze(1)

    def rollout(self, task: str, batch: Batch):
        """Return the continuous trajectory and per-example spill traffic."""
        keys, values, start, ops = batch
        state = self.codes[start]
        writes = restores = 0
        if task == "B":
            bank = self.bind(keys, values)
            inputs = self.graph_inputs(bank, ops)
            modes = torch.full_like(ops, 2)
        elif task == "A":
            inputs = self.register_reads(keys, values, ops).unbind(1)
            modes = torch.ones_like(ops)
        else:
            inputs, writes, restores = self.stack_reads(keys, values, ops.size(1))
            modes = ops
        history = []
        for item, control in zip(inputs, self.mode(modes).unbind(1)):
            read = self.graph_read(state, bank, item) if task == "B" else item
            features = torch.cat((state, read, state * read, control), dim=-1)
            state = self.cell(features)
            history.append(state)
        return torch.stack(history, dim=1), writes, restores

    def trajectory(self, task: str, batch: Batch) -> Tensor:
        return self.rollout(task, batch)[0]


class SpillStack:
    """Eight live frames, with a private LIFO for evicted frames.

    Only a push at capacity can append to the backing store. Data records
    never supply a spill address or a stack pointer.
    """

    def __init__(self):
        self.resident: list[Tensor] = []
        self._spill: list[Tensor] = []
        self.writes = self.restores = 0

    def push(self, frame: Tensor):
        if len(self.resident) == SLOTS:
            self._spill.append(self.resident.pop(0))
            self.writes += 1
        self.resident.append(frame)

    def pop(self) -> Tensor:
        frame = self.resident.pop()
        if self._spill:
            self.resident.insert(0, self._spill.pop())
            self.restores += 1
        return frame


class Hybrid(Persistent):
    """First-write registers with protected overflow and learned content routing."""

    def __init__(self):
        super().__init__()
        # Start at the original scaled dot products, then learn the router.
        # Colors share a query projection and select disjoint sets of values.
        self.node_keys = nn.Parameter(self.codes.T.contiguous() * 0.25)

    def graph_inputs(self, bank: Tensor, ops: Tensor):
        edges = bank.view(-1, SLOTS // CLASSES, CLASSES, CODE)
        rows = torch.arange(bank.size(0))[:, None]
        return edges[rows, ops].unbind(1)

    def graph_read(self, state: Tensor, bank: Tensor, edges: Tensor) -> Tensor:
        weights = (state @ self.node_keys).softmax(-1)
        return torch.bmm(weights.unsqueeze(1), edges).squeeze(1)

    def stack_reads(self, keys: Tensor, values: Tensor, depth: int):
        if depth <= SLOTS:
            return super().stack_reads(keys, values, depth)

        # Resolve writes once, before any pops. The instruction stream
        # determines the valid frame range. Out-of-range keys go to a sink.
        n, length = keys.shape
        dest = keys.masked_fill((keys < 0) | (keys >= depth), depth)
        first = keys.new_full((n, depth + 1), length)
        positions = torch.arange(length).expand_as(keys)
        first.scatter_reduce_(1, dest, positions, reduce="amin")
        source = F.pad(values, (0, 1), value=CLASSES)
        codes = F.pad(self.codes, (0, 0, 0, 1))
        stack = SpillStack()
        for index in first[:, :depth].split(1, dim=1):
            word = source.gather(1, index).squeeze(1)
            stack.push(codes[word])
        reads = tuple(stack.pop() for _ in range(depth))
        return reads, stack.writes, stack.restores
