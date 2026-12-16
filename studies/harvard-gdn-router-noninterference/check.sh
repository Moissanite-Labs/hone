#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 LEAN_NUM_THREADS=1
tmp=$(mktemp -d)
cleanup() {
    local file
    for file in normal optimized strict inputs fast san replay instrumented axioms expected verified; do
        if [[ -f "$tmp/$file" ]]; then unlink "$tmp/$file"; fi
    done
    rmdir "$tmp"
}
trap cleanup EXIT
oracle=python/verify_harvard_gdn_router.py
python3 -I -B "$oracle" >"$tmp/normal"
python3 -I -O -B "$oracle" >"$tmp/optimized"
python3 -I -B -W error "$oracle" >"$tmp/strict"
for mode in normal optimized strict; do cmp certificate.json "$tmp/$mode"; done
python3 -I -B "$oracle" --inputs >"$tmp/inputs"
build=(-std=c11 -pedantic -Wall -Wextra -Werror src/harvard_gdn_router_cert.c)
cc "${build[@]}" -O3 -o "$tmp/fast"
cc "${build[@]}" -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -o "$tmp/san"
"$tmp/fast" --time <"$tmp/inputs" >"$tmp/replay"
"$tmp/san" <"$tmp/inputs" >"$tmp/instrumented"
cmp certificate.json "$tmp/replay"
cmp certificate.json "$tmp/instrumented"
sha256sum certificate.json
(
    cd lean
    lib=HarvardGdnRouterCert
    lake build
    lake env lean "$lib.lean" >"$tmp/axioms"
    sed -nE 's/^theorem ([[:alnum:]_]+).*/\1/p' "$lib.lean" | sort >"$tmp/expected"
    sed -nE "s/^'Harvard\\.([[:alnum:]_]+)' does not depend on any axioms$/\\1/p" \
        "$tmp/axioms" | sort >"$tmp/verified"
    cmp "$tmp/expected" "$tmp/verified"
    count=$(wc -l <"$tmp/verified")
    # The study claims 49 exported theorems. The expected list is derived from
    # the same Lean file under audit, so pin the claimed total here: a quiet
    # reduction of the file must not still pass.
    test "$count" -eq 49
    echo "$count theorems with empty axiom lists"
    lake env python3 -I -B - <<'PY'
import resource
import subprocess
subprocess.run(["leanchecker", "--fresh", "HarvardGdnRouterCert"], check=True)
print("fresh checker peak RSS (Linux KiB)", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
PY
)
