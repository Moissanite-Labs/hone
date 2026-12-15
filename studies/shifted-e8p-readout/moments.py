"""Population excess kurtosis, using the same cyclic test tiling as the MSE."""
import json
import runpy
from fractions import Fraction as F
from pathlib import Path


rotation = runpy.run_path(str(Path(__file__).with_name("rotation.py")))


def run():
    x = rotation["lat"]["samples"](71512, 10000)["outlier"][0]
    result = {}
    for b in rotation["WIDTHS"]:
        vals = list(map(int, rotation["transform"](x, b).flat))
        n, total = len(vals), sum(vals)
        centered = [n*v-total for v in vals]
        s2 = sum(v*v for v in centered)
        result[b] = str(F(n*sum(v**4 for v in centered), s2**2)-3)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
