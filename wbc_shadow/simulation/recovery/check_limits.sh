#!/bin/bash
set -euo pipefail
d=eval/load_test/wbc/runtime
out=${1:-$d/recovery/probe}
mkdir "$out"
export STEADY_SIM_FILTER=1 STEADY_SIM_SPIN=1
unset STEADY_SIM_ASSIST
trial(){
    local label=$1 scene=$2 offset=$3 rc=0
    shift 3
    taskset -c 0,1,5,7,11,13 bash eval/realtime/run.sh "$d/run.py" "$scene" back --cpus 0 1 5 7 11 \
        --sensors field --offset "$offset" --capture 224741 --initial-pitch 2.28 \
        --recover --calibrated-handoff --fade-pitch --ankle-reserve --backup-cpu 13 \
        --out "$out/$label" "$@" >"$out/$label.log" 2>&1 || rc=$?
    echo "$label $rc $(tail -1 "$out/$label.log")"
}
trial retry rand1_733.6 .450 --fault walk-policy --delay-ms 100 --command-lag 2
trial up center_730 0 --fault pitch-up
trial down center_730 0 --fault pitch-down
