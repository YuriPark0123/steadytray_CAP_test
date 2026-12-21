#!/bin/bash
set -eu
d=eval/load_test/wbc/runtime
mode=${1:?probe or batch}
out=${2:?new output folder}
if [[ -n ${LANE:-} ]]; then mkdir -p "$out"; else mkdir "$out"; fi
export STEADY_SIM_SPIN=1
unset STEADY_SIM_ASSIST
mapfile -t scenes < <(tail -n+2 "$d/../summary.csv" |cut -d, -f1)
groups=('2 4 6 16 17' '8 10 12 18 19' '14 20 21 22 23')
trial(){
    local cpu=${groups[$1]} name=$2 scene=$3 offset=$4 rc=0
    shift 4
    local file="$out/${name}_$scene.log"
    taskset -c "${cpu// /,}" bash eval/realtime/run.sh "$d/run.py" "$scene" stand --cpus $cpu \
        --sensors field --offset "$offset" --capture 224741 --initial-pitch 2.28 \
        --recover --calibrated-handoff --fade-pitch --ankle-reserve --desk-bridge \
        --out "$out/$name" "$@" >"$file" 2>&1 || rc=$?
    echo "$scene $name $rc $(tail -1 "$file")"
    [[ -n $(find "$out/$name" -name "${scene}_stand.npz" -size +0c -print -quit) ]]
}
batch(){
    local i offset
    for ((i=$1;i<14;i+=3));do
        printf -v offset '0.%03d' "$((i*75))"
        case "$mode" in
            before) trial "$1" before "${scenes[i]}" "$offset" --fault before-policy ;;
            normal) trial "$1" normal "${scenes[i]}" "$offset" ;;
            blend) trial "$1" blend "${scenes[i]}" "$offset" --fault blend-policy ;;
            after) trial "$1" after "${scenes[i]}" "$offset" --fault after-camera --command-lag 2 ;;
            lift) trial "$1" lift "${scenes[i]}" "$offset" --fault policy ;;
            *) exit 2 ;;
        esac
    done
}
if [[ -n ${LANE:-} ]]; then
    if [[ $LANE == 0 ]]; then groups[0]="0 1 5 7 11"; fi
    batch "$LANE"; exit
fi
if [[ $mode == retry ]]; then
    for attempt in 1 2 3; do trial 0 "retry$attempt" distant_733.6 .300; done
    exit
fi
if [[ $mode == probe ]];then
    trial 0 normal center_730 0 & a=$!
    trial 1 blend center_730 0 --fault blend-policy & b=$!
    trial 2 after center_730 0 --fault after-camera --command-lag 2
else
    batch 0 & a=$!
    batch 1 & b=$!
    batch 2
fi
wait "$a"
wait "$b"
