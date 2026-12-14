#!/bin/sh
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
trap 'exit 1' HUP INT TERM

python3 -I -B oracle.py "$tmp/in" "$tmp/ref" > "$tmp/report"
cat "$tmp/report"
parity() {
    python3 "$@" oracle.py "$tmp/in2" "$tmp/ref2" > "$tmp/report2"
    for name in in ref report; do
        cmp "$tmp/$name" "$tmp/${name}2"
    done
}
parity -I -O -B
parity -I -B -W error
echo "Three isolated Python modes agree on inputs, answers and report"

compile() {
    gcc -std=c11 -pedantic -Wall -Wextra -Werror "$@" replay.c -o "$tmp/check"
    "$tmp/check" < "$tmp/in" > "$tmp/out"
    cmp "$tmp/ref" "$tmp/out"
    # Neither a truncated row nor an out-of-domain record may be accepted.
    for bad in short zero; do
        if "$tmp/check" < "$tmp/$bad" > /dev/null 2> "$tmp/err"; then
            echo "accepted invalid input" >&2
            exit 1
        fi
        grep -Eq '^(bad record length|invalid input)$' "$tmp/err"
    done
}
printf x > "$tmp/short"
head -c 32 /dev/zero > "$tmp/zero"
echo "C11 -O3"
compile -O3
echo "C11 -O1 ASan + UBSan"
compile -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
    -fno-omit-frame-pointer -no-pie
echo "Both replays byte-identical, 0 boundary errors, 0 ULP"
