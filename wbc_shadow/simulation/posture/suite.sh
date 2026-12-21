#!/bin/bash
set -euo pipefail
d=eval/load_test/wbc/runtime
export STEADY_SIM_FILTER=1 STEADY_SIM_SPIN=1
out=${1:-$d/posture/trials}
mkdir "$out"
mapfile -t scenes < <(tail -n+2 "$d/../summary.csv" |cut -d, -f1)
runone(){
    local scene=$1 label=$2 gain=$3 cores=$4
    shift 4
    local log="$out/${label}_$scene.log" rc=0
    taskset -c "${cores// /,}" bash eval/realtime/run.sh "$d/run.py" "$scene" back --cpus $cores \
      --assist .95 --sensors field --pitch-fraction "$gain" --out "$out/$label" "$@" >"$log" 2>&1 || rc=$?
    echo "$scene $label $rc $(tail -1 "$log")"
}
if [[ ${2:-} == pitch ]]; then
    pitch_group(){
        local scene=$1 cores=$2
        for pitch in 2.35 3.18; do
            runone "$scene" "new_$pitch" .65 "$cores" --initial-pitch "$pitch"
            runone "$scene" "old_$pitch" 0 "$cores" --initial-pitch "$pitch"
        done
    }
    pitch_group center_730 '2 4 6 16 17' &
    a=$!
    pitch_group heldout6_731 '8 10 12 18 19' &
    b=$!
    pitch_group heldout8_735 '14 20 21 22 23'
    wait "$a"
    wait "$b"
    exit
fi
batch(){
    local ix name offset
    for ((ix=$1;ix<14;ix+=3)); do
        name=${scenes[ix]}
        printf -v offset '0.%03d' "$((ix*75))"
        if ((ix%2)); then
            runone "$name" old 0 "$2" --offset "$offset"
            runone "$name" new .65 "$2" --offset "$offset"
        else
            runone "$name" new .65 "$2" --offset "$offset"
            runone "$name" old 0 "$2" --offset "$offset"
        fi
    done
}
batch 0 '2 4 6 16 17' &
a=$!
batch 1 '8 10 12 18 19' &
b=$!
batch 2 '14 20 21 22 23'
runone center_730 dropout .65 '14 20 21 22 23' --capture 221146
runone center_730 blend .65 '14 20 21 22 23' --fault blend-policy --recover
wait "$a"
wait "$b"
