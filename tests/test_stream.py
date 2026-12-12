import numpy as np
import pytest
import torch

from honex.model import HoneX
from honex.stream import Stream


@torch.inference_mode()
@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("d,width,depth,length", [(24, 48, 3, 4096), (120, 460, 2, 37)])
def test_stream_parity(d, width, depth, length, persistent):
    torch.manual_seed(17)
    model = HoneX(d, width, depth, persistent=persistent).eval()
    ids = torch.randint(256, (2, length))
    ids[0, :4] = torch.tensor([0, 255, 0, 32])
    expected = model(ids)
    stream = Stream(model)
    np.testing.assert_equal(list(stream.parameters()), [])
    state = stream.initial_state(len(ids))
    initial = state
    actual = torch.empty_like(expected)
    for i in range(length):
        actual[:, i], state = stream(ids[:, i], state)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    nbytes = 24 if persistent else 56
    np.testing.assert_equal(state.numel() * state.element_size(), nbytes * len(ids))
    torch.testing.assert_close(
        initial, torch.full_like(initial, 0 if persistent else 256)
    )


@torch.inference_mode()
@pytest.mark.parametrize("persistent", [False, True])
def test_compiled_snapshot_and_branches(persistent):
    torch.manual_seed(61)
    model = HoneX(48, 128, persistent=persistent)
    stream = Stream(model)
    step = torch.compile(stream, backend="inductor", fullgraph=True)
    ids = torch.tensor([[97, 255], [97, 0]])
    report = torch._dynamo.explain(stream)(ids[:, 0], stream.initial_state(2))
    np.testing.assert_equal((report.graph_count, report.graph_break_count), (1, 0))
    expected = model(ids)
    for p in model.parameters():
        p.zero_()
    _, prefix = step(ids[:, 0], stream.initial_state(2))
    y, _ = step(ids[:, 1], prefix)
    torch.testing.assert_close(y, expected[:, 1], rtol=0, atol=0)
    flipped, _ = step(ids.flip(0)[:, 1], prefix)
    torch.testing.assert_close(flipped, y.flip(0), rtol=0, atol=0)


def test_bad_state():
    torch.manual_seed(103)
    stream = Stream(HoneX(24, 48))
    state = stream.initial_state(1)
    with pytest.raises(ValueError):
        stream(torch.tensor([0]), state[:, :-1])
    with pytest.raises((IndexError, RuntimeError)):
        stream(torch.tensor([256]), state)
