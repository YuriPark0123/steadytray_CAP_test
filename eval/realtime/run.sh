#!/usr/bin/env bash
# Run from a checkout with the G1 simulation dependencies installed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/eval/transfer:$PWD/cap_pnp${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ -z "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" ]]; then
    vendor=50_mesa
    if [[ -c /dev/nvidia0 ]]; then vendor=10_nvidia; fi
    file="/usr/share/glvnd/egl_vendor.d/$vendor.json"
    if [[ -f "$file" ]]; then export __EGL_VENDOR_LIBRARY_FILENAMES="$file"; fi
fi
exec "${CAP_SIM_PYTHON:-python}" "$@"
