#!/usr/bin/env bash
# Run data_collection/scripts/install.sh first on a new robot host.
set -eo pipefail
cd "$(dirname "$0")/.."
source data_collection/scripts/activate.sh
for package in ros-humble-cv-bridge ros-humble-usb-cam v4l-utils; do
    if [[ "$(dpkg-query -W -f='${db:Status-Status}' "$package" 2>/dev/null)" != installed ]]; then
        sudo apt-get install "$package"
    fi
done
python3 -m pip install -r inference/requirements-client.txt
