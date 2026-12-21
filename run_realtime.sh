#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
export CYCLONEDDS_HOME="$HOME/cyclonedds_ws/install/cyclonedds" OPENBLAS_NUM_THREADS=1
exec "$HOME/miniforge3/envs/g1_deploy_real/bin/python" -u realtime_tray.py "$@"
