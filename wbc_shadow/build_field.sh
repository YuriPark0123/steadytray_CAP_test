#!/bin/bash
# Build only. Never open DDS, change modes or start a task.
set -euo pipefail
cd "$(dirname "$0")"
py=${SHADOW_PYTHON:-$HOME/miniforge3/envs/g1_deploy_real/bin/python}
lib=$("$py" - <<'PY'
from pathlib import Path
import mujoco
v = mujoco.__version__
if v not in ('3.2.6', '4.1.0') or mujoco.mj_versionString() != v:
    raise SystemExit('Unsupported MuJoCo build')
print(Path(mujoco.__file__).parent / ('libmujoco.so.' + v))
PY
)
tmp=$(mktemp ./field.XXXXXXXX.so)
trap 'unlink "$tmp"' EXIT
g++ -Wall -Wextra -Werror -O3 -std=c++17 -DFIELD_DESK -fPIC -shared shadow.cpp -I"$(dirname "$lib")/include" "$lib" -Wl,-rpath,"$(dirname "$lib")" -o "$tmp"
mv "$tmp" desk_controller.so
trap - EXIT
