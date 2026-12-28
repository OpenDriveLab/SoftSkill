#!/usr/bin/env bash
# Ubuntu 22.04, with the ROS 2 apt repository and Conda already configured.
set -eo pipefail
cd "$(dirname "$0")/../.."

packages=(
  build-essential cmake python3-dev python3-colcon-common-extensions python3-scipy
  ros-humble-ros-base ros-humble-ament-cmake ros-humble-rosidl-default-generators ros-humble-ros2launch
  ros-humble-xacro ros-humble-robot-state-publisher ros-humble-tf2-ros
  ros-humble-rviz2 ros-humble-rviz-default-plugins
  v4l-utils can-utils ethtool adb alsa-utils libzmq5 libncurses6 libtinfo6
  libgl1 libglib2.0-0 libxkbcommon-x11-0 libxcb-xinerama0
)
missing=()
for pkg in "${packages[@]}"; do
  if [[ "$(dpkg-query -W -f='${db:Status-Status}' "$pkg" 2>/dev/null)" != installed ]]; then
    missing+=("$pkg")
  fi
done
if (( ${#missing[@]} )); then
  sudo apt-get update
  sudo apt-get install "${missing[@]}"
fi

# Keep the installer independent of any active user or ROS workspace packages.
export PYTHONNOUSERSITE=1
unset PYTHONPATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
conda env update -n softskill -f data_collection/environment.yml
bash data_collection/scripts/build_ros.sh
echo 'Next, run source data_collection/scripts/activate.sh'
