#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKIP_LEAN=0
for arg in "$@"; do
  case "$arg" in
    --skip-lean)
      SKIP_LEAN=1
      ;;
    *)
      echo "Usage: $0 [--skip-lean]" >&2
      exit 2
      ;;
  esac
done

export PYTHONDONTWRITEBYTECODE=1
TMPWORK="$(mktemp -d)"
trap 'rm -rf "$TMPWORK"' EXIT

echo "=== [1/7] C11 -O2 and ASan/UBSan Compilation ==="
gcc -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -Wconversion -Wshadow \
  -o "$TMPWORK/honex_24b_o2" "$SCRIPT_DIR/src/honex_24b_cli.c"
gcc -std=c11 -O1 -g -Wall -Wextra -Wpedantic -Werror -Wconversion -Wshadow \
  -fsanitize=address,undefined -fno-sanitize-recover=all \
  -o "$TMPWORK/honex_24b_asan" "$SCRIPT_DIR/src/honex_24b_cli.c"
echo "PASS: C11 -O2 and ASan/UBSan compiled cleanly."

echo "=== [2/7] 5-Way Byte-Identical Parity & Zero-Bare-Assert Audit ==="
if grep -rnE '^[[:space:]]*assert\b' "$SCRIPT_DIR/python/"; then
  echo "ERROR: bare assert statement found in python/." >&2
  exit 1
fi
"$TMPWORK/honex_24b_o2" --parity "$TMPWORK/parity_o2.json"
"$TMPWORK/honex_24b_asan" --parity "$TMPWORK/parity_asan.json"
python3 -I -B "$SCRIPT_DIR/python/honex_24b_oracle.py" --out "$TMPWORK/parity_py1.json"
python3 -I -O -B "$SCRIPT_DIR/python/honex_24b_oracle.py" --out "$TMPWORK/parity_py2.json"
python3 -I -B -W error "$SCRIPT_DIR/python/honex_24b_oracle.py" --out "$TMPWORK/parity_py3.json"

for f in "$TMPWORK/parity_o2.json" "$TMPWORK/parity_asan.json" "$TMPWORK/parity_py1.json" "$TMPWORK/parity_py2.json" "$TMPWORK/parity_py3.json"; do
  if ! cmp -s "$SCRIPT_DIR/receipts/parity_golden.json" "$f"; then
    echo "ERROR: byte mismatch between parity_golden.json and $f" >&2
    exit 1
  fi
done
echo "PASS: 5-way byte-identical parity verified ($(sha256sum "$SCRIPT_DIR/receipts/parity_golden.json" | awk '{print $1}'))."

echo "=== [3/7] 6-Regime Benchmark & C11 Stream-Parity Verification ==="
python3 -I -B "$SCRIPT_DIR/python/run_benchmark.py" \
  --c-bin "$TMPWORK/honex_24b_o2" \
  --verify "$SCRIPT_DIR/receipts/benchmark_receipt.json"

echo "=== [4/7] Strict 22-Mutant Kill Suite ==="
python3 -I -B "$SCRIPT_DIR/python/test_mutations.py"

echo "=== [5/7] SHA256SUMS Integrity Manifest ==="
(cd "$SCRIPT_DIR" && sha256sum -c SHA256SUMS)

echo "=== [6/7] C11 -O2 1,000,000-Token Latency Smoke Check ==="
"$TMPWORK/honex_24b_o2" --bench 1000000

echo "=== [7/7] Pure-Init Lean 4.36.0 Formal Certificate Verification ==="
python3 -I -B - "$SCRIPT_DIR/lean/HoneX24CausalCert.lean" << 'PY'
import pathlib, re, sys

text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
out = []
i, n, depth = 0, len(text), 0
while i < n:
    if depth > 0:
        if i + 1 < n and text[i] == "/" and text[i + 1] == "-":
            depth += 1
            i += 2
        elif i + 1 < n and text[i] == "-" and text[i + 1] == "/":
            depth -= 1
            i += 2
        else:
            if text[i] == "\n":
                out.append("\n")
            i += 1
    else:
        if i + 1 < n and text[i] == "/" and text[i + 1] == "-":
            depth = 1
            i += 2
        elif i + 1 < n and text[i] == "-" and text[i + 1] == "-":
            while i < n and text[i] != "\n":
                i += 1
        else:
            out.append(text[i])
            i += 1
stripped = "".join(out)
m = re.search(r"\b(axiom|sorry|admit|unsafe|native_decide)\b|@\[implemented_by", stripped)
if m is not None:
    sys.stderr.write(f"ERROR: forbidden Lean escape token found: {m.group(0)}\n")
    raise SystemExit(1)
print("PASS: zero forbidden escape tokens in HoneX24CausalCert.lean.")
PY

if [ "$SKIP_LEAN" -eq 1 ]; then
  echo "SKIP: Lean build/leanchecker skipped via --skip-lean."
  exit 0
fi

(
  cd "$SCRIPT_DIR/lean"
  lean --version
  LEAN_NUM_THREADS=1 lake build
  AXIOM_OUT="$(LEAN_NUM_THREADS=1 lake env lean VerifyAxioms.lean)"
  printf '%s\n' "$AXIOM_OUT"
  python3 -I -B - "$AXIOM_OUT" << 'PY'
import re, sys

lines = [ln.strip() for ln in sys.argv[1].splitlines() if ln.strip().startswith("'HoneX24CausalCert.")]
if len(lines) != 40:
    sys.stderr.write(f"ERROR: expected 40 theorem axiom entries, got {len(lines)}\n")
    raise SystemExit(1)
allowed = {"propext"}
zero_ax = 0
propext_only = 0
for ln in lines:
    if ln.endswith("does not depend on any axioms"):
        zero_ax += 1
        continue
    m = re.search(r"depends on axioms: \[(.*)\]$", ln)
    if m is None:
        sys.stderr.write(f"ERROR: unparseable axiom line: {ln}\n")
        raise SystemExit(1)
    axs = {a.strip() for a in m.group(1).split(",") if a.strip()}
    bad = axs - allowed
    if bad:
        sys.stderr.write(f"ERROR: disallowed axioms {sorted(bad)} in: {ln}\n")
        raise SystemExit(1)
    propext_only += 1
print(f"PASS: 40/40 theorems satisfy axioms <= {{propext}} ({zero_ax} literal [], {propext_only} [propext]).")
PY
  LEAN_NUM_THREADS=1 lake env leanchecker --fresh HoneX24CausalCert
  echo "PASS: lake env leanchecker --fresh HoneX24CausalCert exited 0."
)

echo "=== ALL HONEX24 VERIFICATION GATES PASSED ==="
