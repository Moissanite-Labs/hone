#!/bin/sh
set -eu
src=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)/e8p.c
out=${1:?pass an empty build directory}
mkdir -p "$out"
for target in native avx2 san; do
 case $target in native) flags='-O3 -march=native';; avx2) flags='-O3 -mavx2 -mno-avx512f';; san) flags='-O1 -g -march=native -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer';; esac
 cc -std=c11 $flags -Wall -Wextra -Werror -shared -fPIC "$src" -o "$out/$target.so"
 cc -std=c11 $flags -Wall -Wextra -Werror -no-pie -DE8P_TEST_MAIN "$src" -o "$out/test_$target"
 "$out/test_$target"
done
