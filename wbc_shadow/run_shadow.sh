#!/bin/bash
# Standalone read-only observer. No connection unless --interface is explicit.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ -z ${SHADOW_PYTHON:-} && -x "$HOME/miniforge3/envs/g1_deploy_real/bin/python" ]]; then
    SHADOW_PYTHON="$HOME/miniforge3/envs/g1_deploy_real/bin/python"
fi
export SHADOW_PYTHON="${SHADOW_PYTHON:-python}"
if [[ -d "$HOME/cyclonedds_ws/install/cyclonedds" ]]; then
    export CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-$HOME/cyclonedds_ws/install/cyclonedds}"
fi
export OPENBLAS_NUM_THREADS=1
bash "$here/build.sh"
exec "$SHADOW_PYTHON" "$here/observe.py" "$@"
