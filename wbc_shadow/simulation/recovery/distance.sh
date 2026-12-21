#!/bin/bash
set -euo pipefail
d=eval/load_test/wbc/runtime
out=${1:-$d/recovery/distance}
mkdir "$out"
export STEADY_SIM_FILTER=1 STEADY_SIM_SPIN=1 STEADY_SIM_EXTEND_PLATEAU=1
unset STEADY_SIM_ASSIST
mapfile -t scenes < <(tail -n+2 "$d/../summary.csv" |cut -d, -f1)
for i in 12 0 11 3 2 4 5 6 7 8 9 10 1 13;do
    scene=${scenes[i]}
    printf -v offset '0.%03d' "$((i*75))"
    rc=0
    taskset -c 0,1,5,7,11,13 bash eval/realtime/run.sh "$d/run.py" "$scene" back --cpus 0 1 5 7 11 \
        --sensors field --offset "$offset" --capture 224741 --initial-pitch 2.28 \
        --recover --calibrated-handoff --fade-pitch --ankle-reserve --backup-cpu 13 \
        --out "$out/extended" >"$out/$scene.log" 2>&1 || rc=$?
    echo "$scene $rc $(tail -1 "$out/$scene.log")"
    [[ -s "$out/extended/${scene}_back.npz" ]]
done
