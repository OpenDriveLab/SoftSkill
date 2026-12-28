from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from hardware.manus import air_channel_names

from .rotations import quaternion_from_euler

RECORDING_CSV_RE = re.compile(r"^recording_\d{3,}\.csv$")

AIR_CHANNEL_NAMES = air_channel_names()
OUTPUT_FIELDS = (
    [
        "timestamp_unix_s",
        "prompt_text",
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "gripper",
        "gesture",
        "soft_hand_message",
    ]
    + [f"manus_{index}" for index in range(20)]
    + [f"target_angle_{name}" for name in AIR_CHANNEL_NAMES]
)


def list_recording_csvs(dataset_dir: Path) -> list[Path]:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    return sorted(
        path for path in dataset_dir.iterdir() if path.is_file() and RECORDING_CSV_RE.match(path.name)
    )


def reset_ik_warm_start(arm_ik) -> None:
    nq = arm_ik.reduced_robot.model.nq
    arm_ik.init_data = np.zeros(nq)
    arm_ik.history_data = np.zeros(nq)


def row_pose_valid(row: dict[str, str]) -> bool:
    for key in ("x", "y", "z", "roll_deg", "pitch_deg", "yaw_deg", "timestamp_unix_s"):
        if not (row.get(key) or "").strip():
            return False
    return True


def row_quaternion(row: dict[str, str]) -> tuple[float, float, float, float]:
    qx_text = (row.get("qx") or "").strip()
    qy_text = (row.get("qy") or "").strip()
    qz_text = (row.get("qz") or "").strip()
    qw_text = (row.get("qw") or "").strip()
    if all([qx_text, qy_text, qz_text, qw_text]):
        return float(qx_text), float(qy_text), float(qz_text), float(qw_text)

    roll = math.radians(float(row["roll_deg"]))
    pitch = math.radians(float(row["pitch_deg"]))
    yaw = math.radians(float(row["yaw_deg"]))
    return quaternion_from_euler(roll, pitch, yaw)


def copy_soft_hand_fields(row: dict[str, str]) -> dict[str, str]:
    copied: dict[str, str] = {}
    for field in OUTPUT_FIELDS:
        if field in {
            "timestamp_unix_s",
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
            "gripper",
        }:
            continue
        copied[field] = (row.get(field) or "").strip()
    return copied
