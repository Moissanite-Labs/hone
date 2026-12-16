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
PERSISTENT_ARMS = ["hx03", "fifo", "ema", "hx04"]
PERSISTENT_LENGTHS = (128, 4096)
PERSISTENT_ATTACKS = ("random", "reset", "permuted", "decoys")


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


def check_persistent(rows):
    """Fail-closed recomputation of HX04 per-seed counts, paired robust bounds, and recall gate."""
    rows = list(rows)
    require(len(rows) >= 3, "persistent receipt truncated")
    header, body, footer = rows[0], rows[1:-1], rows[-1]
    require(
        header == {"arms": PERSISTENT_ARMS, "parameters": 21360},
        "persistent header",
    )
    require(
        set(footer.keys()) == {"recall_gate"}
        and footer["recall_gate"] in ("WIN", "OBSTRUCTION"),
        "persistent footer",
    )
    expected = len(SEEDS) * (1 + len(PERSISTENT_LENGTHS) * (len(PERSISTENT_ATTACKS) + 1))
    table = index(body, ["seed", "length", "attack"], expected)

    passed = True
    total_4096 = 0
    total_4096_n = 0
    min_robust_frac = 1.0
    min_margin_frac = 1.0
    for seed in SEEDS:
        clean = table[seed, 6, "clean"]
        n_clean = clean["n"]
        require(isinstance(n_clean, int) and n_clean == 1000, f"persistent clean n {seed}")
        for field in ("correct", "shuffled"):
            vals = clean[field]
            require(
                isinstance(vals, list)
                and len(vals) == len(PERSISTENT_ARMS)
                and all(isinstance(v, int) and 0 <= v <= n_clean for v in vals),
                f"persistent clean {field} {seed}",
            )
        for length in PERSISTENT_LENGTHS:
            per_attack = []
            for attack in PERSISTENT_ATTACKS:
                row = table[seed, length, attack]
                n = row["n"]
                require(isinstance(n, int) and n == 1000, f"persistent n {seed} {length} {attack}")
                for field in ("correct", "shuffled"):
                    vals = row[field]
                    require(
                        isinstance(vals, list)
                        and len(vals) == len(PERSISTENT_ARMS)
                        and all(isinstance(v, int) and 0 <= v <= n for v in vals),
                        f"persistent {field} {seed} {length} {attack}",
                    )
                per_attack.append(row["correct"])
                *controls, retained = row["correct"]
                margin = retained - max(controls)
                passed &= 10 * margin >= n
                min_margin_frac = min(min_margin_frac, margin / n)
                if length == 4096:
                    total_4096 += retained
                    total_4096_n += n
            robust_row = table[seed, length, "all"]
            n = robust_row["n"]
            robust = robust_row["correct"]
            require(
                isinstance(n, int)
                and n == 1000
                and isinstance(robust, list)
                and len(robust) == len(PERSISTENT_ARMS)
                and all(isinstance(v, int) and 0 <= v <= n for v in robust),
                f"persistent robust {seed} {length}",
            )
            # Paired union / Frechet bounds for intersection of the four attacks on the same n queries.
            for arm_idx in range(len(PERSISTENT_ARMS)):
                counts = [attack_counts[arm_idx] for attack_counts in per_attack]
                upper = min(counts)
                lower = max(0, sum(counts) - (len(PERSISTENT_ATTACKS) - 1) * n)
                require(
                    lower <= robust[arm_idx] <= upper,
                    f"persistent robust bound {seed} {length} arm {arm_idx}",
                )
            passed &= 10 * robust[-1] >= 9 * n
            min_robust_frac = min(min_robust_frac, robust[-1] / n)

    verdict = "WIN" if passed else "OBSTRUCTION"
    require(footer["recall_gate"] == verdict, "persistent recall_gate mismatch")
    require(passed, "persistent recall_gate OBSTRUCTION")
    return {
        "total_4096": total_4096,
        "total_4096_n": total_4096_n,
        "min_robust_frac": min_robust_frac,
        "min_margin_frac": min_margin_frac,
    }


def check_persistent_text(rows):
    """Fail-closed check of paired HX03 vs HX04 Tiny Shakespeare BPB receipts."""
    table = index(rows, ["seed"], len(SEEDS))
    deltas = []
    for seed in SEEDS:
        require((seed,) in table, f"persistent-text missing seed {seed}")
        row = table[seed,]
        require(row["targets"] == TARGETS["text"], f"persistent-text targets {seed}")
        hx03, hx04, delta = row["hx03"], row["hx04"], row["delta"]
        require(
            all(isinstance(v, (int, float)) and math.isfinite(v) for v in (hx03, hx04, delta))
            and hx03 > 0
            and hx04 > 0,
            f"persistent-text values {seed}",
        )
        require(
            math.isclose(delta, hx04 - hx03, rel_tol=0.0, abs_tol=1e-12),
            f"persistent-text delta {seed}",
        )
        deltas.append(delta)
    return deltas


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
    persistent_rows = list(
        map(json.loads, (HERE / "results/persistent.jsonl").read_text().splitlines())
    )
    persistent_summary = check_persistent(persistent_rows)
    persistent_text_rows = list(
        map(json.loads, (HERE / "results/persistent-text.jsonl").read_text().splitlines())
    )
    text_deltas = check_persistent_text(persistent_text_rows)
    print(
        "HX04 persistent recall 4096",
        f"{persistent_summary['total_4096']}/{persistent_summary['total_4096_n']}",
        f"min robust {persistent_summary['min_robust_frac']:.3%}",
        f"min margin {persistent_summary['min_margin_frac']:.3%}",
        f"text mean delta {statistics.mean(text_deltas):+.6f} bpb",
    )
    print(
        "PASS for exact storage, paired BPB, delayed recall, bounded Dyck counts and HX04 persistent receipts"
    )


if __name__ == "__main__":
    main()
