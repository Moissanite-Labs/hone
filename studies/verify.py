"""Check the recorded paired comparisons without downloading models or corpora."""

import json
import math
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (17, 61, 103)
SIZES = {"small": 139456, "large": 414352}
CONTROLS = {"small8": 139536, "small2": 139552, "large8": 414748, "large2": 414720}
TARGETS = {"text": 60288, "code": 94208}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def index(rows, fields, count):
    result = {}
    for row in rows:
        k = tuple(row[f] for f in fields)
        require(k not in result, f"duplicate {k}")
        result[k] = row
    require(len(result) == count, f"incomplete {fields}")
    return result


def load(name, fields, count):
    path = HERE / name
    rows = (
        json.loads(path.read_text())
        if path.suffix == ".json"
        else map(json.loads, path.read_text().splitlines())
    )
    return index(rows, fields.split(), count)


def digest(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) is not None


def compare(a, b, n, label):
    require(
        a["targets"] == b["targets"] == n
        and a["starts"] == b["starts"]
        and digest(a["starts"]),
        f"unpaired {label}",
    )
    scores = [b["test_bpb"]]
    if b["fmt"].endswith("2"):
        scores.append(b["gptq_bpb"])
    for score in scores:
        require(0 < a["test_bpb"] < score < math.inf, f"no strict win {label}")
    return scores


def main():
    v3 = load("results/lm.jsonl", "scale task seed", 12)
    rope = load("controls/results.jsonl", "fmt task seed", 24)
    compact = load("results/exact.jsonl", "model", 48)
    parity = load("results/parity.jsonl", "model", 12)
    recall = load("results/recall.jsonl", "fmt seed", 18)
    dyck = load("results/dyck.jsonl", "model depth", 24)
    subset = load("results/subset.jsonl", "model", 24)
    v2 = load("diagnosis/results.json", "task seed", 6)

    def receipt(key, old_hash, size):
        row = compact[key,]
        require(row["original_sha256"] == old_hash and digest(old_hash), key)
        require(row["bytes"] == size and digest(row["sha256"]), key)
        return row["sha256"]

    def six(key, h, size):
        r = subset[key,]
        require(r["targets"] == 46208 and r["sha256"] == h and r["bytes"] == size, key)
        return r["test_bpb"]

    print("BPB for v3, RoPE INT8, RoPE INT2 and RoPE INT2 with GPTQ")
    for task, n in TARGETS.items():
        for seed in SEEDS:
            old = v2[task, seed]
            require(
                old["targets"] == n and old["profile"]["out"]["rank"] == 120,
                "diagnostic",
            )
            require(old["bpb"]["base"] < old["bpb"]["e8_full"], "missing collapse")
        for size, budget in SIZES.items():
            rows, excluded = [], []
            for seed in SEEDS:
                a = v3[size, task, seed]
                key = f"{task}-{size}-{seed}"
                p = parity[key,]
                require(
                    a["bytes"] == budget
                    and p["weights"] == a["packed_sha256"]
                    and digest(p["weights"])
                    and digest(p["digest"])
                    and p["logits"] == 4096 * 256
                    and p["inputs"] == parity[f"{task}-small-17",]["inputs"]
                    and digest(p["inputs"]),
                    key,
                )
                scores = [a["test_bpb"]]
                alt = [six(key, p["weights"], budget)] if task == "code" else []
                for bits in ("8", "2"):
                    fmt = size + bits
                    b = rope[fmt, task, seed]
                    require(b["bytes"] == CONTROLS[fmt], fmt)
                    scores += compare(a, b, n, key + bits)
                    for suffix, field in [("", "packed_sha256")] + (
                        [("-gptq", "gptq_sha256")] if bits == "2" else []
                    ):
                        name = f"{task}-{fmt}-{seed}{suffix}"
                        h = receipt(name, b[field], budget)
                        if alt:
                            alt.append(six(name, h, budget))
                rows.append(scores)
                if alt:
                    require(
                        0 < alt[0] < min(alt[1:]) and all(map(math.isfinite, alt)),
                        "six-file scores",
                    )
                    excluded.append(alt)
            for label, values in [(task, rows), ("six files", excluded)]:
                if values:
                    print(
                        budget,
                        label,
                        *(
                            f"{statistics.mean(col):.6f}"
                            for col in zip(*values, strict=True)
                        ),
                    )
                    if label == "six files":
                        print(
                            "six-file wins",
                            sum(r[0] < min(r[1:]) for r in values),
                            "of 3",
                        )

    for size, budget in SIZES.items():
        for seed in SEEDS:
            a = recall[size, seed]
            require(a["bytes"] == budget and digest(a["sha256"]), size)
            for bits in ("8", "2"):
                fmt = size + bits
                b = recall[fmt, seed]
                receipt(f"{fmt}-{seed}", b["sha256"], budget)
                require(b["bytes"] == CONTROLS[fmt], fmt)
                for x, y, (length, n) in zip(
                    a["results"],
                    b["results"],
                    [(32, 256), (1024, 64), (4096, 16)],
                    strict=True,
                ):
                    require(
                        x["length"] == y["length"] == length
                        and x["n"] == y["n"] == n
                        and x["inputs"] == y["inputs"]
                        and digest(x["inputs"]),
                        "unpaired recall",
                    )
                    require(
                        0 <= x["correct"] <= n and 0 <= y["correct"] <= n,
                        "invalid count",
                    )
                    if length > 32:
                        require(x["correct"] > y["correct"], f"recall {size} {seed}")
            for depth in (4, 8, 12, 16):
                d = dyck[f"{size}-{seed}", depth]
                require(
                    d["weights"] == a["sha256"]
                    and d["length"] == 1024
                    and d["n"] == 256,
                    "Dyck routing",
                )
                require(
                    d["membership"] == d["outer"] == 256
                    and d["close"] == 256 * 512
                    and digest(d["inputs"])
                    and d["inputs"] == dyck[f"small-{seed}", depth]["inputs"],
                    "Dyck counts",
                )
        for fmt in (size, size + "8", size + "2"):
            print(
                fmt,
                "recall",
                *(
                    sum(recall[fmt, s]["results"][i]["correct"] for s in SEEDS)
                    for i in range(3)
                ),
            )
        for field in ("membership", "outer", "close"):
            print(
                size,
                field,
                *(
                    sum(dyck[f"{size}-{s}", d][field] for s in SEEDS)
                    for d in (4, 8, 12, 16)
                ),
            )

    speed = load("results/speed.jsonl", "model length trial", 54)
    for model in ("small", "large", "rope8"):
        for length in (128, 1024, 4096):
            trials = [speed[model, length, i] for i in range(6)]
            require(
                len({r["sum"] for r in trials}) == 1
                and all(
                    0 < r["wall_s"] < math.inf
                    and 0 < r["cpu_s"] < math.inf
                    and math.isfinite(r["sum"])
                    and r["tokens"] == 4096
                    for r in trials
                ),
                "timing",
            )
            print(
                model,
                length,
                "median tok/s",
                round(statistics.median(4096 / r["wall_s"] for r in trials)),
            )
    print("PASS for exact storage, paired BPB, delayed recall and bounded Dyck counts")


if __name__ == "__main__":
    main()
