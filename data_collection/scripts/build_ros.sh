#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
# The ROS generators need Ubuntu's system Python, even inside Conda.
export PATH="/usr/bin:$PATH"
# Humble's rosidl_adapter can truncate non-ASCII paths to generated IDL files.
/usr/bin/python3 - <<'PY'
import subprocess, tempfile
with tempfile.TemporaryDirectory(prefix="softskill-build-", dir="/tmp") as build:
    subprocess.run(["colcon", "build", "--build-base", build,
                    "--base-paths", "hardware/ros", "third_party/piper_ros",
                    "--cmake-args", "-DBUILD_TESTING=OFF", "-DPython3_EXECUTABLE=/usr/bin/python3"],check=True)
PY
