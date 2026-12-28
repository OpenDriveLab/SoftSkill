"""Load the collection environment before importing native Python extensions."""

import os
import sys

from .config import ROOT


def activate_runtime():
    """Reuse an active workspace or restart this entry point once under softskill."""
    overlay = str(ROOT / "install" / "piper_ros_control")
    activated = os.environ.pop("_SOFTSKILL_REEXEC", None)
    if (
        sys.version_info[:2] == (3, 10)
        and os.environ.get("CONDA_DEFAULT_ENV") == "softskill"
        and overlay in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep)
    ):
        return
    if activated:
        raise SystemExit(
            "SoftSkill requires Python 3.10 and ROS 2 Humble. Run bash data_collection/scripts/install.sh"
        )

    # Pass the script and arguments as separate parameters, including arbitrary prompt text.
    activate = ROOT / "data_collection" / "scripts" / "activate.sh"
    os.environ["_SOFTSKILL_REEXEC"] = "1"
    os.execvp(
        "bash",
        ["bash", "-c", 'source "$0" && exec "$CONDA_PREFIX/bin/python3" "$@"', str(activate), *sys.argv],
    )
