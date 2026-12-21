#!/bin/bash
# G1 + Revo2: 기본 들기는 손목 roll을 고정하고 양쪽 팔꿈치를 굽힌다.
set -eu
cd "$(dirname "$(realpath "$0")")"
export CYCLONEDDS_HOME="$HOME/cyclonedds_ws/install/cyclonedds" OPENBLAS_NUM_THREADS=1
exec "$HOME/miniforge3/envs/g1_deploy_real/bin/python" -u bottle_to_tray.py "$@"
