#!/bin/bash
set -euo pipefail
bash eval/load_test/wbc/runtime/validation/run.sh "${1:?output directory required}" settle_stress
