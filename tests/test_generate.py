from io import BytesIO

import numpy as np
import pytest
import torch

from honex.export import ModelConfig, save_pretrained
from honex.generate import _prompt, main
from honex.packed import pack
from honex.stream import Stream


@torch.inference_mode()
@pytest.mark.parametrize("arch", ["hone", "hone-persistent"])
def test_cli_binary_and_sampling(tmp_path, arch):
    torch.manual_seed(17)
    cfg = ModelConfig(arch, 24, 48)
    model = cfg.build()
    save_pretrained(model, cfg, tmp_path)
    packed = tmp_path / "model.hx"
    packed.write_bytes(pack(model))
    prompt = b"\xff\x00abc\n"

    def run(path, *args):
        output = BytesIO()
        main([str(path), "--tokens", "9", *args], source=BytesIO(prompt), sink=output)
        return output.getvalue()

    expected = bytearray(prompt)
    for _ in range(9):
        logits = model(torch.tensor([list(expected)]))
        expected.append(int(logits[0, -1].argmax()))
    for path in (tmp_path, packed):
        np.testing.assert_equal(run(path), bytes(expected[len(prompt) :]))
    sampled = run(packed, "--temperature", "0.9", "--seed", "61")
    np.testing.assert_equal(
        sampled, run(tmp_path, "--temperature", "0.9", "--seed", "61")
    )
    np.testing.assert_equal(len(sampled), 9)
    with pytest.raises(SystemExit):
        main([str(packed)], source=BytesIO(), sink=BytesIO())


@torch.inference_mode()
@pytest.mark.parametrize("arch", ["hone", "hone-persistent"])
@pytest.mark.parametrize("prompt", [b"\x00", bytes(range(256)) + b"\xff" * 3844])
def test_chunked_prompt(prompt, arch):
    torch.manual_seed(17)
    model = ModelConfig(arch, 24, 48).build()
    decoder = Stream(model)
    token, state = _prompt(BytesIO(prompt), decoder.initial_state(1))
    actual, _ = decoder(token, state)
    ref = model(torch.tensor([list(prompt)]))[:, -1]
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
