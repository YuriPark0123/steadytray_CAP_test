#!/bin/bash
set -eu
d=eval/load_test/wbc/runtime
out=${1:-$d/validation/fade_stress}
mkdir "$out"
export STEADY_SIM_FILTER=1 STEADY_SIM_SPIN=1
unset STEADY_SIM_ASSIST
trial(){
    local label=$1 key=$2 pitch=$3 rc=0
    shift 3
    taskset -c 0,1,3,5,7 bash eval/realtime/run.sh "$d/run.py" center_730 back --cpus 0 1 3 5 7 \
        --sensors field --capture "$key" --initial-pitch "$pitch" --calibrated-handoff --fade-pitch \
        --out "$out/$label" "$@" >"$out/$label.log" 2>&1 || rc=$?
    echo "$label $rc $(tail -1 "$out/$label.log")"
}
trial first 221146 3.18
trial second 222043 2.35
trial policy 224741 2.28 --fault blend-policy --recover
trial camera 224741 2.28 --fault after-camera --recover
trial walkfault 224741 2.28 --fault walk-policy --recover
