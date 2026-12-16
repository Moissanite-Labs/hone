#!/usr/bin/env bash
set -euo pipefail

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-1}"

if [ -d "$HOME/.local/bin" ]; then
  export PATH="$HOME/.local/bin:$PATH"
fi

TMPDIR_WORK="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_WORK"' EXIT

echo "[1/6] Static hygiene checks (Lean proof escapes & Python bare asserts)"
if grep -rnE '^[[:space:]]*(axiom|sorry|admit|unsafe|@\[implemented_by)([^[:alnum:]_]|$)' "$STUDY_DIR/lean/TikhonovDmoCert.lean"; then
  echo "ERROR: Forbidden proof escape or custom axiom found in TikhonovDmoCert.lean" >&2
  exit 1
fi
if grep -rnE '\b(sorry|admit|native_decide)\b' "$STUDY_DIR/lean/TikhonovDmoCert.lean"; then
  echo "ERROR: Forbidden tactic or escape found in TikhonovDmoCert.lean" >&2
  exit 1
fi
if grep -rnE '^[[:space:]]*assert([[:space:]]|\()' "$STUDY_DIR/python/"; then
  echo "ERROR: Bare assert statement found in python/" >&2
  exit 1
fi

echo "[2/6] Exact Python verifier (3-mode -I parity vs golden certificate.json)"
python3 -I -B "$STUDY_DIR/python/verify_tikhonov_dmo.py" "$TMPDIR_WORK/py_base.json"
python3 -I -O -B "$STUDY_DIR/python/verify_tikhonov_dmo.py" "$TMPDIR_WORK/py_opt.json"
python3 -I -B -W error "$STUDY_DIR/python/verify_tikhonov_dmo.py" "$TMPDIR_WORK/py_werr.json"
cmp -s "$STUDY_DIR/certificate.json" "$TMPDIR_WORK/py_base.json"
cmp -s "$STUDY_DIR/certificate.json" "$TMPDIR_WORK/py_opt.json"
cmp -s "$STUDY_DIR/certificate.json" "$TMPDIR_WORK/py_werr.json"
echo "PASS: Python 3-mode (-I -B, -I -O -B, -I -B -W error) byte-identical to certificate.json"

echo "[3/6] Strict ISO C11 verifier & benchmark (-O3)"
cc -std=c11 -Wall -Wextra -Werror -pedantic -O3 \
  -o "$TMPDIR_WORK/tikhonov_dmo_cert_O3" "$STUDY_DIR/src/tikhonov_dmo_cert.c" -lm
"$TMPDIR_WORK/tikhonov_dmo_cert_O3" "$TMPDIR_WORK/c_O3.json"
cmp -s "$STUDY_DIR/certificate.json" "$TMPDIR_WORK/c_O3.json"
"$TMPDIR_WORK/tikhonov_dmo_cert_O3" --bench
echo "PASS: C11 -O3 byte-identical and --bench verified"

echo "[4/6] Strict ISO C11 verifier & benchmark (ASan + UBSan)"
cc -std=c11 -Wall -Wextra -Werror -pedantic -O1 \
  -fsanitize=address,undefined -fno-sanitize-recover=all \
  -o "$TMPDIR_WORK/tikhonov_dmo_cert_san" "$STUDY_DIR/src/tikhonov_dmo_cert.c" -lm
"$TMPDIR_WORK/tikhonov_dmo_cert_san" "$TMPDIR_WORK/c_san.json"
cmp -s "$STUDY_DIR/certificate.json" "$TMPDIR_WORK/c_san.json"
"$TMPDIR_WORK/tikhonov_dmo_cert_san" --bench
echo "PASS: C11 ASan/UBSan byte-identical and --bench verified"

echo "[5/6] Pure-Init Lean 4 build, 143/143 literal [] axiom audit, and leanchecker --fresh"
flock "${LEAN_BUILD_LOCK:-/tmp/lean_build.lock}" bash -lc '
  set -euo pipefail
  cd "$1"
  lean --version
  lake build
  OUT="$(lake env lean VerifyAxioms.lean 2>&1)"
  printf "%s\n" "$OUT"
  TOTAL="$(printf "%s\n" "$OUT" | grep -c "^'\''TikhonovDmoCert\." || true)"
  CLEAN="$(printf "%s\n" "$OUT" | grep -c "does not depend on any axioms$" || true)"
  BAD="$(printf "%s\n" "$OUT" | grep -c "depends on axioms:" || true)"
  if [ "$TOTAL" -ne 143 ] || [ "$CLEAN" -ne 143 ] || [ "$BAD" -ne 0 ]; then
    echo "ERROR: Expected 143/143 literal-[]-axiom theorems, got clean=${CLEAN} total=${TOTAL} bad=${BAD}" >&2
    exit 1
  fi
  lake env leanchecker --fresh TikhonovDmoCert
  echo "PASS: ${CLEAN}/${TOTAL} theorems depend on literally [] axioms and pass leanchecker --fresh"
' _ "$STUDY_DIR/lean"

echo "[6/6] Mutation-kill suite (68 distinct runtime mutants across Python, C11, and inputs)"
python3 -I -B "$STUDY_DIR/python/mutate_tikhonov_dmo.py"

echo "ALL CHECKS PASSED"
