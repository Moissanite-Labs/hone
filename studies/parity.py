"""Compare all logits on a real 4096-byte stream for every packed model."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from honex.packed import unpack
from studies.corpus import arrays, sha


@torch.inference_mode()
def check(path, binary):
    task = path.stem.split("-")[0]
    x = arrays(task, "test")[0][:4096].tobytes()
    weights = path.read_bytes()
    logits = unpack(weights)(torch.tensor([list(x)]))[0].numpy()
    raw = subprocess.check_output([binary, path], input=x)
    output = np.frombuffer(raw, np.float32).reshape(4096, 256)
    np.testing.assert_array_equal(output, logits)
    return {
        "model": path.stem,
        "weights": sha(weights),
        "inputs": sha(x),
        "logits": logits.size,
        "digest": sha(raw),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--decoder", default="build/decode")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for path in args.models:
        print(json.dumps(check(path, args.decoder)), flush=True)


if __name__ == "__main__":
    main()
