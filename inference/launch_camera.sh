#!/usr/bin/env bash
# Use the actual video device for each view. Run once per camera.
set -eo pipefail
source /opt/ros/humble/setup.bash
if [[ $# != 2 || ( $1 != wrist && $1 != front ) ]]; then
    echo "Usage: bash inference/launch_camera.sh wrist|front /dev/videoN" >&2
    exit 2
fi
if ! device=$(readlink -e -- "$2"); then
    echo "Camera $2 not found. Run v4l2-ctl --list-devices to find the current video node." >&2
    exit 1
fi
options=()
case "${1:-}" in
    wrist)
        format=mjpeg2rgb
        # Match collection on UVC cameras whose V4L2 names differ from usb_cam's.
        options=(-p brightness:=64)
        controls=$(v4l2-ctl -d "$device" --list-ctrls)
        if grep -qw auto_exposure <<< "$controls" && grep -qw exposure_time_absolute <<< "$controls"; then
            v4l2-ctl -d "$device" --set-ctrl=auto_exposure=1 --set-ctrl=exposure_time_absolute=100
        fi
        for control in white_balance_automatic focus_automatic_continuous; do
            if grep -qw "$control" <<< "$controls"; then
                v4l2-ctl -d "$device" --set-ctrl="$control=0"
            fi
        done
        ;;
    front) format=yuyv ;;
esac
echo "Starting ${1} camera on $device -> /${1}_camera/image_raw"
exec ros2 run usb_cam usb_cam_node_exe --ros-args \
    -r "__ns:=/${1}_camera" -p "video_device:=$device" \
    -p image_width:=640 -p image_height:=480 -p framerate:=30.0 \
    -p io_method:=mmap -p "pixel_format:=$format" \
    -p autoexposure:=false -p exposure:=100 "${options[@]}"
