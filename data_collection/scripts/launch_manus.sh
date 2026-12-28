#!/usr/bin/env bash
set -eo pipefail
if (( $# )); then
  echo "Usage: bash data_collection/scripts/launch_manus.sh" >&2
  exit 2
fi
root="$(cd "$(dirname "$0")/../../hardware/manus" && pwd)"
sdk="${MANUS_SDK_LIB_DIR:-$root/ManusSDK/lib}"
if [[ ! -r "$sdk/libManusSDK.so" && -t 0 ]]; then
  echo "Could not find $sdk/libManusSDK.so" >&2
  read -er -p "Directory containing libManusSDK.so > " sdk
fi
if [[ -n "$sdk" && "$sdk" != /* ]]; then
  sdk="$PWD/$sdk"
fi
if [[ -z "$sdk" || ! -r "$sdk/libManusSDK.so" ]]; then
  echo "Set MANUS_SDK_LIB_DIR to the folder containing libManusSDK.so." >&2
  exit 1
fi
cd "$root"
export LD_LIBRARY_PATH="$sdk${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec ./ManusBridge_LinuxMinimum.out
