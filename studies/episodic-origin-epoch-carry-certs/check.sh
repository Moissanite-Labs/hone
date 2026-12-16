#!/bin/sh
# Full verification: Python three-mode parity, C11 dual builds with
# certificate byte-identity and throughput, Lean build and fresh check.
set -eu
# Correctness is checked on every run. The throughput gate only runs with
# --bench, so a slow (for example hosted) machine cannot fail the
# certificate comparisons on a timing outcome.
BENCH=0
case "${1:-}" in
  --bench) BENCH=1 ;;
  "") ;;
  *) echo "usage: $0 [--bench]" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 LEAN_NUM_THREADS=1
cd "$(dirname "$0")"
ROOT="$(pwd)"
TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT

echo "== Python exact oracle (three modes) =="
python3 -I -B python/verify_episodic_certs.py "$TMPD/cert_py.json"
python3 -I -O -B python/verify_episodic_certs.py "$TMPD/cert_py_o.json" >/dev/null
python3 -I -B -W error python/verify_episodic_certs.py "$TMPD/cert_py_w.json" >/dev/null
cmp "$ROOT/certificate.json" "$TMPD/cert_py.json"
cmp "$TMPD/cert_py.json" "$TMPD/cert_py_o.json"
cmp "$TMPD/cert_py.json" "$TMPD/cert_py_w.json"
echo "python parity ok"

echo "== C11 verifier (-O3) =="
gcc -std=c11 -pedantic -Wall -Wextra -Werror -O3 \
  -o "$TMPD/episodic_certs" src/episodic_certs.c
"$TMPD/episodic_certs" "$TMPD/cert_c.json" > "$TMPD/c_out.txt"
cat "$TMPD/c_out.txt"
cmp "$ROOT/certificate.json" "$TMPD/cert_c.json"
RATE="$(sed -n 's/^throughput_checks_per_sec=//p' "$TMPD/c_out.txt")"
echo "c11 parity ok (measured $RATE checks/s, not gated)"
if [ "$BENCH" -eq 1 ]; then
  "$TMPD/episodic_certs" --bench > "$TMPD/bench_out.txt"
  BENCH_RATE="$(sed -n 's/^throughput_checks_per_sec=//p' "$TMPD/bench_out.txt")"
  if [ -z "$BENCH_RATE" ] || [ "$BENCH_RATE" -lt 20000000 ]; then
    echo "bench throughput gate failed: $BENCH_RATE" >&2
    exit 1
  fi
  echo "bench throughput ok ($BENCH_RATE checks/s)"
fi

echo "== C11 verifier (ASan/UBSan) =="
gcc -std=c11 -pedantic -Wall -Wextra -Werror -O1 \
  -fsanitize=address,undefined -o "$TMPD/episodic_asan" src/episodic_certs.c
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 \
  "$TMPD/episodic_asan" "$TMPD/cert_asan.json" > "$TMPD/asan_out.txt"
cmp "$ROOT/certificate.json" "$TMPD/cert_asan.json"
echo "sanitizer parity ok"

echo "== Lean certificates =="
(cd lean && lake build)
(cd lean && lake env leanchecker --fresh EpisodicOriginEpochCarryCert)
(cd lean && lake env lean EpisodicOriginEpochCarryCert.lean) > "$TMPD/axioms.txt" 2>&1
if grep -E "depends on axioms: \[" "$TMPD/axioms.txt" >/dev/null; then
  echo "nonempty axiom list found" >&2
  exit 1
fi
EXPECTED_THMS="$(awk '/^namespace EpisodicCerts/,/^end EpisodicCerts/' lean/EpisodicOriginEpochCarryCert.lean | grep -c '^theorem ')"
EMPTY_COUNT="$(grep -c "does not depend on any axioms" "$TMPD/axioms.txt")"
if [ "$EMPTY_COUNT" -ne "$EXPECTED_THMS" ]; then
  echo "axiom report mismatch: $EMPTY_COUNT of $EXPECTED_THMS theorems" >&2
  exit 1
fi
echo "lean ok ($EMPTY_COUNT/$EXPECTED_THMS empty axiom reports)"
echo "ALL CHECKS PASSED"
