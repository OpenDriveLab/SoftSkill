#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source data_collection/scripts/activate.sh
/usr/bin/python3 -c 'from piper_sdk import C_PiperInterface'

usb_address() {
    ethtool -i "$1" | awk '$1 == "bus-info:" {print $2}'
}

address="${1:-${PIPER_USB_ADDRESS:-}}"
interfaces=$(ip -br link show type can | awk '{print $1}')
if [[ -z "$interfaces" ]]; then
    echo "No CAN adapter detected." >&2
    exit 1
fi
mapfile -t ports <<< "$interfaces"
matches=()
for port in "${ports[@]}"; do
    usb=$(usb_address "$port")
    echo "CAN interface $port | USB $usb"
    if [[ -n "$usb" && ( -z "$address" || "$usb" == "$address" ) ]]; then
        matches+=("$port")
    fi
done
if [[ -z "$address" && ${#ports[@]} -gt 1 ]]; then
    echo "Multiple CAN adapters. Select the arm by USB address. No driver started." >&2
    echo "Usage: bash data_collection/scripts/launch_piper.sh <USB-address>" >&2
    exit 1
fi
if [[ ${#matches[@]} -ne 1 ]]; then
    echo "Expected one CAN adapter matching USB address '$address'. No driver started." >&2
    exit 1
fi

# Keep the selected interface name on multi-adapter systems. Another arm may own can-piper.
can_port="${matches[0]}"
if [[ -z "$address" ]]; then
    address=$(usb_address "$can_port")
    can_port=can-piper
fi
bash third_party/piper_ros/can_activate.sh "$can_port" 1000000 "$address"
if [[ -z "$address" || "$(usb_address "$can_port")" != "$address" ]]; then
    echo "$can_port does not match the selected USB address. Driver not started." >&2
    exit 1
fi

# An UP interface can still be unable to exchange frames with the arm.
details=$(ip -details link show dev "$can_port")
bus_state=$(awk '$1 == "can" && $2 == "state" {print $3}' <<< "$details")
bitrate=$(awk '$1 == "bitrate" {print $2}' <<< "$details")
if [[ "$bus_state" != ERROR-ACTIVE || "$bitrate" != 1000000 ]]; then
    echo "$can_port state ${bus_state:-unknown}, bitrate ${bitrate:-unknown}. Driver not started." >&2
    echo "Check Piper power, CAN wiring and bus state." >&2
    exit 1
fi
exec ros2 launch piper_ros_control start_single_piper.launch.py can_port:="$can_port"
