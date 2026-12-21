#!/bin/bash
set -euo pipefail
d=eval/load_test/wbc/runtime
export STEADY_SIM_FILTER=1 STEADY_SIM_SPIN=1
out=${1:-$d/posture/continuity}
mkdir "$out"
mapfile -t scenes < <(tail -n+2 "$d/../summary.csv" |cut -d, -f1)
trial(){
    local scene=$1 pitch=$2 cores=$3 offset=$4 rc=0
    local file="$out/${pitch}_${scene}.log"
    taskset -c "${cores// /,}" bash eval/realtime/run.sh "$d/run.py" "$scene" back --cpus $cores --assist .95 \
        --sensors field --pitch-fraction .65 --continuity .4 --initial-pitch "$pitch" --offset "$offset" \
        --out "$out/$pitch" >"$file" 2>&1 || rc=$?
    echo "$pitch $scene $rc $(tail -1 "$file")"
}
group(){
    local i offset
    for pitch in 3.18 2.35;do trial "$2" "$pitch" "$3" 0;done
    for ((i=$1;i<14;i+=3));do
        printf -v offset '0.%03d' "$((i*75))"
        trial "${scenes[i]}" 0 "$3" "$offset"
    done
}
group 0 center_730 '2 4 6 16 17' &
a=$!
group 1 heldout6_731 '8 10 12 18 19' &
b=$!
group 2 heldout8_735 '14 20 21 22 23'
wait "$a"
wait "$b"
