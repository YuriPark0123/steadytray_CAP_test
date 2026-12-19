#!/bin/bash
# G1 + Revo2: 병을 트레이 가운데에 놓고 양손으로 손잡이 잡기.  옵션: --step / --plan / --handles-only / --no-vis
cd "$(dirname "$(realpath "$0")")"
export CYCLONEDDS_HOME="$HOME/cyclonedds_ws/install/cyclonedds" OPENBLAS_NUM_THREADS=1
exec "$HOME/miniforge3/envs/g1_deploy_real/bin/python" -u bottle_to_tray.py "$@"
