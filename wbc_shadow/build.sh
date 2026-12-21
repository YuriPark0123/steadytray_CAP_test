#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mj=$("${SHADOW_PYTHON:-python}" - <<'PY'
import mujoco, pathlib
if mujoco.__version__ != '3.2.6':
    raise SystemExit('Shadow requires MuJoCo 3.2.6. Set SHADOW_PYTHON to a matching interpreter.')
print(pathlib.Path(mujoco.__file__).parent)
PY
)
tmp=$(mktemp ./observer.XXXXXXXX.so)
trap 'unlink "$tmp"' EXIT
g++ -Wall -Wextra -Werror -O3 -std=c++17 -fPIC -shared shadow.cpp -I"$mj/include" "$mj"/libmujoco.so.* -Wl,-rpath,"$mj" -o "$tmp"
mv "$tmp" observer.so
trap - EXIT
