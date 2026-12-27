#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/renocore"
cp "$root"/src/renocore/*.{py,h} "$tmp/renocore/"
gcc -std=c11 -Wall -Wextra -Werror -fPIC -pthread -shared -O1 -g \
    -ffp-contract=off -fno-omit-frame-pointer -fsanitize=address,undefined \
    -o "$tmp/renocore/librenocore.so" "$root/src/renocore/pool.c" -lm
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$tmp${PYTHONPATH:+:$PYTHONPATH}"
export ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1
# Preload libstdc++ so ASan can resolve __cxa_throw at startup.
preload=$(gcc -print-file-name=libasan.so)
cxx=$(gcc -print-file-name=libstdc++.so.6)
if [[ -f "$cxx" ]]; then
    preload+=":$cxx"
fi
LD_PRELOAD="$preload" python - "$tmp" "$root/tests" "$@" <<'PY'
import sys
from pathlib import Path
import pytest
from renocore import _binding
assert Path(_binding._lib._name).resolve() == Path(sys.argv[1]) / "renocore/librenocore.so"
sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", *sys.argv[2:]]))
PY
