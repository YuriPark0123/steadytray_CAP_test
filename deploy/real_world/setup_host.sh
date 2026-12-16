#!/usr/bin/env bash
# Host laptop/PC setup for SteadyTray real-robot deployment (Ubuntu 20.04/22.04, x86_64).
# Run from the repository root:  bash deploy/real_world/setup_host.sh
set -euo pipefail

ENV=g1_deploy_real
eval "$(conda shell.bash hook)"

# 1) conda env from the repo. CMake >= 4 refuses the old `cmake_minimum_required` in the
#    `apriltag` pip package -> the build fails without this policy override.
export CMAKE_POLICY_VERSION_MINIMUM=3.5
if ! conda env list | grep -q "^${ENV} "; then
  conda env create -f deploy/deploy_real/environment.yml
fi
conda activate "$ENV"

# 2) Unitree SDK (needs CycloneDDS 0.10.x)
if ! python -c "import unitree_sdk2py" 2>/dev/null; then
  mkdir -p third_party && cd third_party
  if ! python -c "import cyclonedds" 2>/dev/null; then
    [ -d cyclonedds ] || git clone https://github.com/eclipse-cyclonedds/cyclonedds -b releases/0.10.x
    (cd cyclonedds && mkdir -p build install && cd build && cmake .. -DCMAKE_INSTALL_PREFIX=../install -DBUILD_EXAMPLES=OFF && cmake --build . --target install -j"$(nproc)")
    export CYCLONEDDS_HOME="$PWD/cyclonedds/install"
    echo "export CYCLONEDDS_HOME=$CYCLONEDDS_HOME" >> ~/.bashrc
  fi
  [ -d unitree_sdk2_python ] || git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
  pip install -e unitree_sdk2_python
  cd ..
fi

# 3) sanity checks
python - <<'EOF'
import torch, apriltag, cv2, pyrealsense2, unitree_sdk2py
print("imports OK | torch", torch.__version__)
pol = torch.jit.load("exported/policy_9999.pt")
print("policy loads OK")
EOF
echo
echo "Next: give the robot-side ethernet interface a static IP, e.g."
echo "  sudo ip addr add 192.168.123.99/24 dev <IFACE> && sudo ip link set <IFACE> up"
echo "  ping 192.168.123.161   # G1 motion control board"
