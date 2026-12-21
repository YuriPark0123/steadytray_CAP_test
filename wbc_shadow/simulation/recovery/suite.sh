#!/bin/bash
set -euo pipefail
d=eval/load_test/wbc/runtime
mode=${1:?test mode required}
out=${2:-$d/recovery/$mode}
mkdir "$out"
export STEADY_SIM_FILTER=1 STEADY_SIM_SPIN=1
unset STEADY_SIM_ASSIST
mapfile -t scenes < <(tail -n+2 "$d/../summary.csv" |cut -d, -f1)
cores=('2 4 6 16 17' '8 10 12 18 19' '14 20 21 22 23')
extra=(3 9 15)
trial(){
    local cpu=${cores[$1]} spare=${extra[$1]} name=$2 scene=$3 offset=$4 rc=0
    shift 4
    local file="$out/${name}_$scene.log"
    taskset -c "${cpu// /,},$spare" bash eval/realtime/run.sh "$d/run.py" "$scene" back --cpus $cpu \
        --sensors field --offset "$offset" --capture 224741 --initial-pitch 2.28 \
        --recover --calibrated-handoff --fade-pitch --ankle-reserve --backup-cpu "$spare" \
        --out "$out/$name" "$@" >"$file" 2>&1 || rc=$?
    echo "$scene $name $rc $(tail -1 "$file")"
    [[ -n $(find "$out/$name" -name "${scene}_back.npz" -size +0c -print -quit) ]]
}
batch(){
    local i offset
    for ((i=$1;i<14;i+=3));do
        printf -v offset '0.%03d' "$((i*75))"
        case "$mode" in
            fault) trial "$1" mid "${scenes[i]}" "$offset" --fault walk-policy ;;
            medium) trial "$1" medium "${scenes[i]}" "$offset" --walk-seconds 3.2 ;;
            nominal) trial "$1" normal "${scenes[i]}" "$offset" ;;
            lag) trial "$1" lag4 "${scenes[i]}" "$offset" --fault walk-policy --delay-ms 100 --command-lag 2 ;;
            *) exit 2 ;;
        esac
    done
}
if [[ $mode == standby ]];then
    trial 0 spare center_731 .150 --fault standby-policy --walk-tick 3300 --walk-seconds 3.4 & a=$!
    trial 1 primary center_730 0 --fault walk-policy --walk-seconds 3.2 & b=$!
    trial 2 dual center_730 0 --fault both-policy --walk-seconds 3.2
elif [[ $mode == stress ]];then
    (trial 0 early center_730 0 --fault walk-policy --walk-tick 2000
     trial 0 late center_730 0 --fault walk-policy --walk-tick 3260 --delay-ms 150
     trial 0 both center_730 0 --fault both-policy) & a=$!
    (trial 1 fast center_730 0 --fault walk-policy --walk-tick 2180 --delay-ms 10
     trial 1 long center_730 0 --fault walk-policy --walk-tick 2830 --delay-ms 500
     trial 1 camera center_730 0 --fault walk-camera) & b=$!
    trial 2 handoff center_730 0 --fault blend-policy
    trial 2 stand center_730 0 --fault after-camera
    trial 2 last center_730 0 --fault walk-policy --walk-tick 3420
else
    batch 0 & a=$!
    batch 1 & b=$!
    batch 2
fi
wait "$a"
wait "$b"
