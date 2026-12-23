#!/bin/bash
# Run at most four CPU renderers at once to limit memory use.
set -eu
cd "$(dirname "$0")/../../.."
dir=eval/pedestal/bridge_design
mkdir -p "$dir/data/views"
if (( $# == 0 )); then
    set -- l1-index24 l2-index24 l3-index24 l4-index24 l5-index24 l6-cap l7-index24 l8-index24 \
        l3-four3 l3-four4 l3-four6 l3-fourpad3 l3-fourpad4 l3-fourpad6 \
        l1-lateral l2-lateral l3-lateral l4-lateral l5-lateral l7-lateral l8-lateral \
        l3-load4 l3-load5 l3-load6 l3-rubber4 l3-rubber5 l3-rubber6 l3-resist l3-padhook
fi
printf '%s\n' "$@" | xargs -n 1 -P 4 bash eval/realtime/run.sh "$dir/camera_replay.py"
