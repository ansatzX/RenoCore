#!/usr/bin/env bash
# Keep the Python runtime out of LSan.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
lib=$(python -c 'from renocore import Pool
with Pool(1) as p:
    print(p.blas._name)')
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1
for name in test_ffi_capi test_block_leaks; do
    gcc -std=c11 -Wall -Wextra -Werror -pthread -O1 -g -no-pie -DRENOCORE_STANDALONE \
        -ffp-contract=off -fno-omit-frame-pointer -fsanitize=address,undefined,leak \
        -o "$tmp/$name" "$root/tests/$name.c" -lm -ldl
    "$tmp/$name" "$lib"
    echo "$name passed"
done
