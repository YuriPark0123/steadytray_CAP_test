#!/bin/bash
# Offline only. Prefer deployment Python, report any fallback. Never start DDS.
set -euo pipefail
cd "$(dirname "$0")/.."
deploy="$HOME/miniforge3/envs/g1_deploy_real/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=""
export DESK_DEPLOY_ENV=unavailable
for candidate in "${DESK_PYTHON:-$deploy}" "$HOME/miniforge3/envs/g1_deploy/bin/python"; do
    if [[ -x "$candidate" ]] && "$candidate" -c 'import numpy,mujoco,sys; sys.exit(mujoco.__version__!="3.2.6")' 2>/dev/null; then
        py=$candidate
        if [[ $py == "$deploy" ]]; then export DESK_DEPLOY_ENV=matched; fi
        break
    fi
    if [[ -n ${DESK_PYTHON:-} ]]; then break; fi
done
if [[ -z $py ]]; then
    echo "DESK_CHECK missing MuJoCo 3.2.6 or NumPy in selected Python" >&2
    exit 2
fi
trap 'echo "DESK_CHECK failed line=$LINENO python=$py" >&2' ERR
mj=$("$py" - <<'PY'
import mujoco, pathlib
if mujoco.__version__ != '3.2.6':
    raise SystemExit("expected MuJoCo 3.2.6, found "+mujoco.__version__)
print(pathlib.Path(mujoco.__file__).parent)
PY
)
work=$(mktemp -d)
trap 'if [[ -f "$work/bench.so" ]]; then unlink "$work/bench.so"; fi; rmdir "$work"' EXIT
g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror -DDESK_REPLAY -fPIC -shared wbc_shadow/shadow.cpp \
    -I"$mj/include" "$mj"/libmujoco.so.* -Wl,-rpath,"$mj" -o "$work/bench.so"
"$py" -m wbc_shadow.desk.verify "$work/bench.so"
