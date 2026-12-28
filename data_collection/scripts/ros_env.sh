#!/usr/bin/env bash
# Source from a launch script or from an activated Python 3.10 environment.
_softskill_env() {
    local root site
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
    if [[ ! -r "$root/install/setup.bash" ]]; then
        echo "Run bash data_collection/scripts/build_ros.sh first." >&2
        return 1
    fi
    source "$root/install/setup.bash" || return 1
    # ROS uses /usr/bin/python3 for console scripts. Expose the matching SDK.
    if [[ -n "${CONDA_PREFIX:-}" ]] && [[ "$(python -c 'import sys; print(sys.version_info[:2])')" == "$( /usr/bin/python3 -c 'import sys; print(sys.version_info[:2])')" ]]; then
        site="$(python -c 'import site; print(site.getsitepackages()[0])')"
        export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$site"
    fi
}
_softskill_env
