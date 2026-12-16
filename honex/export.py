"""Portable FP32 master checkpoints. The packed inference format is separate."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .rope import Rope


@dataclass(frozen=True)
class ModelConfig:
    arch: str = "hone"
    d: int = 120
    width: int = 460
    depth: int = 2
    heads: int | None = None

    def build(self):
        if self.arch == "rope" and self.heads is not None:
            return Rope(self.d, self.width, self.depth, self.heads)
        if self.arch in ("hone", "hone-persistent") and self.heads is None:
            from .model import HoneX

            return HoneX(
                self.d,
                self.width,
                self.depth,
                persistent=self.arch == "hone-persistent",
            )
        raise ValueError("Hone-X takes no heads, RoPE needs an explicit head count")

    def metadata(self):
        return {
            "model_type": "hone_rope" if self.arch == "rope" else "hone_x_v3",
            "architectures": ["Rope" if self.arch == "rope" else "HoneX"],
            "vocab_size": 256,
            "torch_dtype": "float32",
            "config_version": 1,
            "config": asdict(self),
        }


def _digest(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


def save_pretrained(model, cfg: ModelConfig, directory):
    """Save the unwrapped module, including persistent buffers and no optimizer."""
    from .model import HoneX

    if isinstance(model, Rope):
        actual = ModelConfig(
            "rope",
            model.emb.embedding_dim,
            model.blocks[0].up.out_features,
            len(model.blocks),
            model.blocks[0].heads,
        )
    elif isinstance(model, HoneX):
        arch = "hone-persistent" if model.persistent else "hone"
        actual = ModelConfig(arch, model.d, model.width, model.depth)
    else:
        raise TypeError("expected an unwrapped HoneX or Rope")
    if actual != cfg:
        raise ValueError("model configuration mismatch")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.cpu().contiguous() for k, v in model.state_dict().items()}
    if any(
        v.is_floating_point() and v.dtype != torch.float32 for v in tensors.values()
    ):
        raise ValueError("expected FP32 master state")
    metadata = cfg.metadata()
    temp = directory / "model.safetensors.tmp"
    save_file(
        tensors, temp, metadata={"format": "pt", "config_sha256": _digest(metadata)}
    )
    temp.replace(directory / "model.safetensors")
    temp = directory / "config.json.tmp"
    temp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temp.replace(directory / "config.json")


def load_pretrained(directory, device="cpu"):
    """Read a local export, rejecting a mismatched config or lossy dtype conversion."""
    directory = Path(directory)
    metadata = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    cfg = ModelConfig(**metadata["config"])
    with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as f:
        digest = (f.metadata() or {}).get("config_sha256")
        if metadata != cfg.metadata() or digest != _digest(metadata):
            raise ValueError("model configuration mismatch")
        names = f.keys()
        state = {k: f.get_tensor(k) for k in names}
    model = cfg.build()
    expected = model.state_dict()
    if expected.keys() != state.keys() or any(
        expected[k].dtype != v.dtype for k, v in state.items()
    ):
        raise ValueError("invalid state keys or tensor types")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), cfg
