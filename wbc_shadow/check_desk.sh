#!/bin/bash
# Offline only. Prefer deployment Python, report any fallback. Never start DDS.
set -euo pipefail
cd "$(dirname "$0")/.."
deploy="$HOME/miniforge3/envs/g1_deploy_real/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export DESK_POLICY="${DESK_POLICY:-$HOME/workspace/shy/SteadyTray/steadytray/exported/policy_9999.pt}"
# Report why the deployment interpreter was skipped. Never install packages
# or mix two environments in the same process.
probe(){
    if [[ ! -x "$1" ]]; then printf '%s' missing_python; return; fi
    "$1" - <<'PYTHON'
try:
    import numpy
    import mujoco
except ModuleNotFoundError as exc:
    print("missing_" + str(exc.name))
except Exception as exc:
    print("import_" + type(exc).__name__)
else:
    print("ok" if mujoco.__version__ in ("3.2.6", "4.1.0") else "mujoco_" + mujoco.__version__)
PYTHON
}
deploy_status=$(probe "$deploy") || deploy_status=python_failed
export DESK_DEPLOY_STATUS="$deploy_status"
export DESK_DEPLOY_ENV=unavailable
if [[ -n ${DESK_PYTHON:-} ]]; then
    py=$DESK_PYTHON
elif [[ $deploy_status == ok ]]; then
    py=$deploy
else
    py="$HOME/miniforge3/envs/g1_deploy/bin/python"
fi
if [[ "$py" == "$deploy" ]]; then
    status=$deploy_status
    export DESK_DEPLOY_ENV=matched
else
    status=$(probe "$py") || status=python_failed
fi
if [[ $status != ok ]]; then
    echo "DESK_CHECK v3 deploy=$deploy_status selected=$status" >&2
    exit 2
fi
trap 'echo "DESK_CHECK failed line=$LINENO python=$py" >&2' ERR
lib=$("$py" - <<'PY'
import mujoco, pathlib
root = pathlib.Path(mujoco.__file__).parent
if (mujoco.__version__ not in ('3.2.6', '4.1.0') or
        not (root/'include/mujoco/mujoco.h').is_file() or
        not (root/('libmujoco.so.' + mujoco.__version__)).is_file()):
    raise SystemExit("missing or incompatible MuJoCo headers/library in "+str(root))
print(root/('libmujoco.so.' + mujoco.__version__))
PY
)
mj=$(dirname "$lib")
work=$(mktemp -d)
trap 'if [[ -f "$work/bench.so" ]]; then unlink "$work/bench.so"; fi; rmdir "$work"' EXIT
g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror -DDESK_REPLAY -fPIC -shared wbc_shadow/shadow.cpp \
    -I"$mj/include" "$lib" -Wl,-rpath,"$mj" -o "$work/bench.so"
"$py" -m wbc_shadow.desk.verify "$work/bench.so"
