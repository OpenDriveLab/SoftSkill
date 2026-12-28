#!/usr/bin/env bash
set -eo pipefail

if (( $# > 1 )) || [[ $# == 1 && $1 != --wifi ]]; then
    echo "Usage: bash data_collection/scripts/launch_vr.sh [--wifi]" >&2
    exit 2
fi

source "$(dirname "${BASH_SOURCE[0]}")/activate.sh"

if [[ ${1:-} != --wifi ]]; then
    # ADB starts its daemon on demand. Target USB only unless a serial was supplied.
    device=(-d)
    if [[ -n ${ANDROID_SERIAL:-} ]]; then
        device=(-s "$ANDROID_SERIAL")
    fi
    if ! adb "${device[@]}" reverse tcp:8018 tcp:8018; then
        echo "USB forwarding failed. Connect the headset, allow USB debugging and rerun this command." >&2
        echo "For multiple USB devices, set ANDROID_SERIAL to the headset serial from adb devices." >&2
        exit 1
    fi
    echo "USB forwarding configured. Once the server is listening, log in at 127.0.0.1:8018 on the headset."
fi

exec ros2 launch vr_data_pub receive_vr_controller_only.launch.py
