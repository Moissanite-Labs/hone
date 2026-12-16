import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from honex import train
from honex.export import ModelConfig, load_pretrained, save_pretrained
from honex.rope import Rope


def test_matching():
    with torch.device("meta"):
        for name in train.PRESETS:
            h, r = (train.preset(name, arch) for arch in ("hone", "rope"))
            np.testing.assert_equal((h.d, h.depth), (r.d, r.depth))
            n, m = (sum(p.numel() for p in cfg.build().parameters()) for cfg in (h, r))
            np.testing.assert_array_less(abs(n - m) / n, 0.002)


def test_rope_is_causal_and_supports_bf16():
    torch.manual_seed(17)
    model = Rope(64, 128)
    tokens = torch.randint(256, (2, 16))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = model(tokens)
        changed = tokens.clone()
        changed[:, 8:] ^= 255
        z = model(changed)
    np.testing.assert_equal(y.dtype, torch.bfloat16)
    torch.testing.assert_close(y[:, :8], z[:, :8], atol=0, rtol=0)
    y.float().square().mean().backward()
    np.testing.assert_equal(
        all(torch.isfinite(p.grad).all() for p in model.parameters()), True
    )


@pytest.mark.parametrize("arch", ["hone", "hone-persistent", "rope"])
def test_safetensors_roundtrip(tmp_path, arch):
    torch.manual_seed(17)
    cfg = train.preset("small", arch)
    model = cfg.build().eval()
    tokens = torch.randint(256, (2, 17))
    save_pretrained(model, cfg, tmp_path)
    loaded, restored = load_pretrained(tmp_path)
    np.testing.assert_equal(restored, cfg)
    np.testing.assert_equal(loaded.training, False)
    torch.testing.assert_close(loaded.state_dict(), model.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(loaded(tokens), model(tokens), atol=0, rtol=0)

    config = tmp_path / "config.json"
    metadata = json.loads(config.read_text())
    metadata["config"]["width"] += 4
    config.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="mismatch"):
        load_pretrained(tmp_path)


def test_export_rejects_lossy_state(tmp_path):
    cfg = ModelConfig("rope", 32, 48, 2, 4)
    with pytest.raises(ValueError, match="FP32"):
        save_pretrained(cfg.build().half(), cfg, tmp_path)


@pytest.mark.parametrize("arch", ["hone", "hone-persistent", "rope"])
def test_resume_after_interruption(tmp_path, arch, monkeypatch, capsys):
    data = tmp_path / "train"
    valid = tmp_path / "valid"
    data.write_bytes(bytes(range(256)))
    valid.write_bytes(bytes(range(42)))
    args = [
        "--arch",
        arch,
        "--train",
        str(data),
        "--valid",
        str(valid),
        "--steps",
        "3",
        "--batch",
        "2",
        "--context",
        "8",
        "--accum",
        "2",
        "--save-every",
        "2",
    ]
    ref = tmp_path / "full"
    run = tmp_path / "restart"
    train.main(args + ["--out", str(ref)])
    save = train._checkpoint

    def interrupt(*args, **kwargs):
        save(*args, **kwargs)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(train, "_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            train.main(args + ["--out", str(run)])
    # The previous default was HX03. Omitting --arch on restart must preserve it.
    resume = args[2:] + ["--out", str(run), "--resume"]
    train.main(resume)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    np.testing.assert_equal(rows[-2]["start_step"], 2)
    np.testing.assert_equal(rows[-2]["config"]["arch"], arch)
    np.testing.assert_equal(
        (rows[-1]["train_tokens"], rows[-1]["valid_tokens"]), (96, 40)
    )
    np.testing.assert_equal(rows[-1]["valid_bpb"], rows[2]["valid_bpb"])
    reference = load_pretrained(ref)[0].state_dict()
    actual = load_pretrained(run)[0].state_dict()
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    data.write_bytes(bytes(range(255)))
    with pytest.raises(ValueError, match="resume"):
        train.main(resume)


def test_energy_meter_uses_visible_cuda_uuid(monkeypatch):
    calls = []
    fake = SimpleNamespace(
        nvmlInit=lambda: calls.append("init"),
        nvmlShutdown=lambda: calls.append("shutdown"),
        nvmlDeviceGetHandleByUUID=lambda uuid: calls.append(uuid) or 7,
        nvmlDeviceGetTotalEnergyConsumption=lambda handle: handle * 1000,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="abc")
    )
    with train._energy_meter(True) as read:
        np.testing.assert_equal(read(), 7000)
    np.testing.assert_equal(calls, ["init", "GPU-abc", "shutdown"])


@pytest.mark.skipif(
    os.getenv("HONE_CUDA_SMOKE") != "1", reason="opt-in CUDA worker smoke test"
)
@pytest.mark.parametrize("arch", ["hone", "rope"])
def test_cuda_worker(tmp_path, arch, capsys):
    train_data = tmp_path / "train"
    valid_data = tmp_path / "valid"
    train_data.write_bytes(bytes(range(256)) * 32)
    valid_data.write_bytes(bytes(range(255, -1, -1)) * 2)
    out = tmp_path / "run"
    train.main(
        [
            "--arch",
            arch,
            "--train",
            str(train_data),
            "--valid",
            str(valid_data),
            "--out",
            str(out),
            "--preset",
            "10m",
            "--steps",
            "2",
            "--batch",
            "2",
            "--device",
            "cuda",
            "--bf16",
            "--compile",
            "--nvml",
        ]
    )
    last = json.loads(capsys.readouterr().out.splitlines()[-1])
    np.testing.assert_equal(last["train_tokens"], 512)
    np.testing.assert_equal(np.isfinite(last["valid_bpb"]), True)
    np.testing.assert_array_less(0.0, last["nvml_avg_power_w"])
    model, cfg = load_pretrained(out)
    np.testing.assert_equal(cfg, train.preset("10m", arch))
    np.testing.assert_equal(
        all(p.dtype == torch.float32 for p in model.parameters()), True
    )
    if arch == "hone":
        from honex.stream import Stream

        with torch.inference_mode():
            model.cuda()
            decoder = Stream(model)
            step = torch.compile(decoder, fullgraph=True)
            state = decoder.initial_state(2)
            ids = torch.arange(16, device="cuda").view(2, 8)
            expected = model(ids)
            scores = []
            for token in ids.unbind(1):
                logits, state = step(token, state)
                scores.append(logits)
            torch.testing.assert_close(torch.stack(scores, 1), expected, atol=0, rtol=0)
