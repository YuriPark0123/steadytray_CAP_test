#!/bin/bash
# Standalone, receive-only. The interface must be supplied explicitly.
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^[a-zA-Z0-9_.-]+$ ]]; then
    echo 'Usage: bash wbc_shadow/check_standing.sh eth0' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
out="$HOME/shadow_$(date +%Y%m%d_%H%M%S)_pitch65.npz"
if [[ -e "$out" ]]; then
    echo "File already exists: $out" >&2
    exit 1
fi
status=0
bash "$here/run_shadow.sh" --interface "$1" --seconds 10 --pitch-fraction 0.65 --out "$out" || status=$?
if [[ -s "$out" ]]; then
    printf 'NPZ %s\n' "$out"
else
    echo 'No recording saved.' >&2
fi
exit "$status"
