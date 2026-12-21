#!/bin/bash
set -euo pipefail
d=eval/load_test/wbc/runtime
out=${1:-$d/validation/paired}
mode=${2:-paired}
case "$mode" in
    paired|fade|lag4|settle|settle4|stress|settle_stress) ;;
    *) echo "Unknown test: $mode" >&2; exit 2 ;;
esac
mkdir "$out"
export STEADY_SIM_FILTER=1 STEADY_SIM_SPIN=1
unset STEADY_SIM_ASSIST
mapfile -t scenes < <(tail -n+2 "$d/../summary.csv" |cut -d, -f1)
runone(){
    local cores=$1 name=$2 scene=$3 off=$4 rc=0
    shift 4
    local log="$out/${name}_$scene.log"
    taskset -c "${cores// /,}" bash eval/realtime/run.sh "$d/run.py" "$scene" back --cpus $cores --sensors field --offset "$off" --out "$out/$name" "$@" >"$log" 2>&1 || rc=$?
    echo "$scene $name $rc $(tail -1 "$log")"
    [[ -n $(find "$out/$name" -name "${scene}_back.npz" -size +0c -print -quit) ]]
}
batch(){
    local ix off scene kind
    for ((ix=$1;ix<14;ix+=3));do
        scene=${scenes[ix]}
        printf -v off '0.%03d' "$((ix*75))"
        local order=(base fixed)
        if ((ix%2));then order=(fixed base);fi
        if [[ $mode == fade || $mode == lag4 || $mode == settle || $mode == settle4 ]];then order=("$mode");fi
        for kind in "${order[@]}";do
            local opts=(--assist .95)
            if [[ $kind == fixed ]];then opts=(--calibrated-handoff);fi
            if [[ $kind == fade ]];then opts=(--calibrated-handoff --fade-pitch);fi
            if [[ $kind == lag4 ]];then opts=(--calibrated-handoff --fade-pitch --command-lag 2);fi
            if [[ $kind == settle || $kind == settle4 ]];then
                opts=(--calibrated-handoff --fade-pitch --settle-before-walk)
                if [[ $kind == settle4 ]];then opts+=(--command-lag 2);fi
            fi
            runone "$2" "$kind" "$scene" "$off" --capture 224741 --initial-pitch 2.28 "${opts[@]}"
        done
    done
}
cores=('2 4 6 16 17' '8 10 12 18 19' '14 20 21 22 23')
if [[ $mode == stress || $mode == settle_stress ]];then
    profile=(--calibrated-handoff)
    if [[ $mode == settle_stress ]];then profile+=(--fade-pitch --settle-before-walk);fi
    stress(){
        local cpu=${cores[$1]}
        runone "$cpu" "$2" center_730 0 "${profile[@]}" --capture "$3" --initial-pitch "$4" "${@:5}"
    }
    (stress 0 first 221146 3.18; stress 0 second 222043 2.35; stress 0 delay4 224741 2.28 --command-lag 2) & a=$!
    (stress 1 policy 224741 2.28 --fault blend-policy --recover; stress 1 camera 224741 2.28 --fault after-camera --recover) & b=$!
    stress 2 delay2 224741 2.28 --command-lag 1
    stress 2 walkfault 224741 2.28 --fault walk-policy --recover
else
    batch 0 "${cores[0]}" & a=$!
    batch 1 "${cores[1]}" & b=$!
    batch 2 "${cores[2]}"
fi
wait "$a"
wait "$b"
