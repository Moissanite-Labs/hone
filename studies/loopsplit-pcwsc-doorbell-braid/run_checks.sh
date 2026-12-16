#!/bin/sh
# Reproduce every number quoted in README.md. Builds go to a temp dir.
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "== python three-mode parity =="
python3 -I -B braid.py verify fixture.txt > "$TMP/mode1.json"
python3 -I -O -B braid.py verify fixture.txt > "$TMP/mode2.json"
python3 -I -B -W error braid.py verify fixture.txt > "$TMP/mode3.json"
cmp "$TMP/mode1.json" "$TMP/mode2.json"
cmp "$TMP/mode1.json" "$TMP/mode3.json"
cmp "$TMP/mode1.json" verification.json
sha256sum "$TMP/mode1.json"

echo "== python fixture regeneration =="
python3 -I -B braid.py emit-fixture "$TMP/fixture.txt"
cmp fixture.txt "$TMP/fixture.txt"

echo "== python tests =="
python3 -B -m unittest test_braid

echo "== strict C11 -O3 =="
cc -std=c11 -Wall -Wextra -Werror -O3 -o "$TMP/braid_o3" braid.c
"$TMP/braid_o3" verify fixture.txt > "$TMP/c_o3.json"
cmp "$TMP/c_o3.json" verification.json
"$TMP/braid_o3" mutants
"$TMP/braid_o3" bench 2000000 > "$TMP/bench.txt"
cat "$TMP/bench.txt"
# The work done is deterministic (125 checks on each of 2,000,000 cases);
# the rate depends on the host, so it is printed but not gated.
grep -qx "cases=2000000" "$TMP/bench.txt"
grep -qx "checks=250000000" "$TMP/bench.txt"
grep -qx "sink=2000000" "$TMP/bench.txt"

echo "== strict C11 -O1 ASan+UBSan =="
# The verifier allocates no heap; the leak detector is disabled because
# it cannot run under the sandbox tracer used for local reproduction.
ASAN_OPTIONS=detect_leaks=0 cc -std=c11 -Wall -Wextra -Werror -O1 \
    -fsanitize=address,undefined -o "$TMP/braid_asan" braid.c
ASAN_OPTIONS=detect_leaks=0 "$TMP/braid_asan" verify fixture.txt \
    > "$TMP/c_asan.json"
cmp "$TMP/c_asan.json" verification.json
ASAN_OPTIONS=detect_leaks=0 "$TMP/braid_asan" mutants

echo "== ablation (exact rational, python) =="
python3 -I -B braid.py ablation

echo "ALL CHECKS PASS"
