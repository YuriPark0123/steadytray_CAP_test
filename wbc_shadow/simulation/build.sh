#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-$(realpath ../../../../cyclonedds/install)}"
dd=$CYCLONEDDS_HOME
mj=${MUJOCO_DIR:-$HOME/miniconda3/envs/g1_deploy/lib/python3.11/site-packages/mujoco}
export LD_LIBRARY_PATH="$dd/lib:${LD_LIBRARY_PATH:-}"
mkdir -p build
"$dd/bin/idlc" -o build SimTorque.idl
gcc -O2 -fPIC -I"$dd/include" -c build/SimTorque.c -o build/SimTorque.o
g++ -Wall -Wextra -Werror -O3 -std=c++17 -pthread -fPIC -shared loop.cpp -Ibuild -I.. -I"$mj/include" -I"$dd/include" build/SimTorque.o "$mj"/libmujoco.so.* -L"$dd/lib" -lddsc -Wl,-rpath,"$dd/lib:$mj" -o build/runtime.new.so
mv build/runtime.new.so build/runtime.so
