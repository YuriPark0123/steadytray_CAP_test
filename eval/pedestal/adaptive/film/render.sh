#!/bin/bash
set -eu
cd "$(dirname "$0")/../../../.."
p=eval/pedestal/adaptive/film
out=$1
jobs=${2:-8}
mkdir -p "$out"
pids=()
for ((i=0;i<jobs;i++)); do
 bash eval/realtime/run.sh "$p/timeline.py" "$out" "$i" "$jobs" >"$out/render-$i.log" 2>&1 &
 pids+=($!)
done
code=0
for pid in "${pids[@]}"; do wait "$pid" || code=1; done
exit "$code"
