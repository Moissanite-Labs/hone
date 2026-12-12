#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

echo "[1/3] Building Pure-Init Lean 4.36.0 module BraidedMlaRopeFlash..."
LEAN_NUM_THREADS=1 OMP_NUM_THREADS=1 lake build

echo "[2/3] Verifying literal [] kernel axioms across all public theorems and replaying via leanchecker --fresh..."
AXIOM_OUT="$(LEAN_NUM_THREADS=1 OMP_NUM_THREADS=1 lake env lean VerifyAxioms.lean)"
NON_EMPTY="$(printf '%s\n' "$AXIOM_OUT" | grep -v 'does not depend on any axioms$' || true)"
if [ -n "$NON_EMPTY" ]; then
  echo "FAIL: unexpected kernel axiom dependency:" >&2
  echo "$NON_EMPTY" >&2
  exit 1
fi
diff -u axioms_manifest.txt <(printf '%s\n' "$AXIOM_OUT")
LEAN_NUM_THREADS=1 OMP_NUM_THREADS=1 lake env leanchecker --fresh BraidedMlaRopeFlash

echo "[3/3] Running exact-Q verifier & 22-mutant zero-shared-code suite across 3 isolated Python modes..."
PY="${PYTHON:-python3}"
TMP1="$(mktemp)"
TMP2="$(mktemp)"
TMP3="$(mktemp)"
TMP4="$(mktemp)"
TMP5="$(mktemp)"
TMP6="$(mktemp)"
trap 'rm -f "$TMP1" "$TMP2" "$TMP3" "$TMP4" "$TMP5" "$TMP6"' EXIT

CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 "$PY" -I -B verify_braided_mla_rope_flash.py > "$TMP1"
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 "$PY" -I -O -B verify_braided_mla_rope_flash.py > "$TMP2"
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 "$PY" -I -B -W error verify_braided_mla_rope_flash.py > "$TMP3"
cmp -s "$TMP1" "$TMP2"
cmp -s "$TMP1" "$TMP3"

CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 "$PY" -I -B test_braided_mla_rope_flash_independent.py > "$TMP4"
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 "$PY" -I -O -B test_braided_mla_rope_flash_independent.py > "$TMP5"
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 "$PY" -I -B -W error test_braided_mla_rope_flash_independent.py > "$TMP6"
cmp -s "$TMP4" "$TMP5"
cmp -s "$TMP4" "$TMP6"
cat "$TMP4"
echo "ALL_CHECKS_PASSED=1"
