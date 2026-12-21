#!/bin/bash
# Offline, no RPC or DDS entities. Never replace a deployment library.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${SHADOW_PYTHON:-$HOME/miniforge3/envs/g1_deploy_real/bin/python}
export SHADOW_PYTHON="$py"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ -d "$HOME/cyclonedds_ws/install/cyclonedds" ]]; then
    export CYCLONEDDS_HOME="$HOME/cyclonedds_ws/install/cyclonedds"
fi
"$py" - <<'PY'
from pathlib import Path
import subprocess, sys, tempfile, shutil
with tempfile.TemporaryDirectory(prefix="offline-field-") as tmp:
    for name in ("steady_handoff.py", "logs/1221_195216", "wbc_shadow"):
        p = Path(tmp)/name
        if Path(name).is_dir():
            shutil.copytree(name, p, ignore=shutil.ignore_patterns("*.so", "__pycache__", "simulation"))
        else:
            shutil.copyfile(name, p)
    subprocess.run(["bash","wbc_shadow/build_field.sh"], cwd=tmp, check=True)
    subprocess.run([sys.executable,"-m","unittest","wbc_shadow.desk.test_field"], cwd=tmp, check=True)
    subprocess.run([sys.executable,"-m","wbc_shadow.desk.check_field"], cwd=tmp, check=True)
PY
