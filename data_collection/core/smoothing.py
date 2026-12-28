from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from .rotations import euler_from_quaternion, quaternion_from_euler

POSE_FIELDS = ("x", "y", "z", "roll_deg", "pitch_deg", "yaw_deg")
JOINT_FIELDS = tuple(f"joint{index}" for index in range(1, 7))


def _validate_window(window: int, polyorder: int) -> int:
    if window < 3:
        raise ValueError("--window must be >= 3")
    if window % 2 == 0:
        window += 1
        print(f"[WARN] --window must be odd; using {window}", flush=True)
    if polyorder >= window:
        raise ValueError("--polyorder must be smaller than --window")
    return window


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if not fieldnames or not rows:
        raise RuntimeError(f"No rows in {csv_path.name}")
    return fieldnames, rows


def _write_csv_rows(csv_path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, quoting=csv.QUOTE_NONNUMERIC)
        writer.writeheader()
        writer.writerows(rows)


def _quat_angular_error_deg(q0: np.ndarray, q1: np.ndarray) -> float:
    dot = abs(float(np.dot(q0, q1)))
    dot = min(1.0, dot)
    return math.degrees(2.0 * math.acos(dot))


def _rows_to_pose_arrays(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.array([[float(row[key]) for key in ("x", "y", "z")] for row in rows], dtype=float)
    rpy_deg = np.array(
        [[float(row[key]) for key in ("roll_deg", "pitch_deg", "yaw_deg")] for row in rows],
        dtype=float,
    )
    return xyz, rpy_deg


def _rpy_deg_to_quats(rpy_deg: np.ndarray) -> np.ndarray:
    quats = np.zeros((len(rpy_deg), 4), dtype=float)
    for index, (roll_deg, pitch_deg, yaw_deg) in enumerate(rpy_deg):
        roll = math.radians(roll_deg)
        pitch = math.radians(pitch_deg)
        yaw = math.radians(yaw_deg)
        qx, qy, qz, qw = quaternion_from_euler(roll, pitch, yaw)
        quats[index] = np.array([qx, qy, qz, qw], dtype=float)
        norm = np.linalg.norm(quats[index])
        if norm > 0.0:
            quats[index] /= norm
    return quats


def _quats_to_rpy_deg(quats: np.ndarray) -> np.ndarray:
    rpy_deg = np.zeros((len(quats), 3), dtype=float)
    for index, (qx, qy, qz, qw) in enumerate(quats):
        roll, pitch, yaw = euler_from_quaternion((qx, qy, qz, qw))
        rpy_deg[index] = np.degrees([roll, pitch, yaw])
    return rpy_deg


def _repair_outlier_mask(mask: np.ndarray) -> np.ndarray:
    repaired = mask.copy()
    n = len(mask)
    index = 0
    while index < n:
        if not repaired[index]:
            index += 1
            continue
        start = index
        while index < n and repaired[index]:
            index += 1
        end = index
        left = start - 1
        right = end
        if left < 0 and right >= n:
            repaired[start:end] = False
        elif left < 0:
            repaired[start:end] = False
        elif right >= n:
            repaired[start:end] = False
    return repaired


def _interpolate_outliers(values: np.ndarray, outlier_mask: np.ndarray) -> np.ndarray:
    cleaned = values.copy()
    n = len(values)
    index = 0
    while index < n:
        if not outlier_mask[index]:
            index += 1
            continue
        start = index
        while index < n and outlier_mask[index]:
            index += 1
        end = index
        left = start - 1
        right = end
        if left < 0 or right >= n:
            continue
        for frame in range(start, end):
            alpha = (frame - left) / float(right - left)
            cleaned[frame] = (1.0 - alpha) * cleaned[left] + alpha * cleaned[right]
    return cleaned


def _detect_pose_outliers(
    xyz: np.ndarray,
    quats: np.ndarray,
    pos_thresh_m: float,
    ori_thresh_deg: float,
) -> np.ndarray:
    n = len(xyz)
    mask = np.zeros(n, dtype=bool)
    for index in range(1, n):
        pos_step = float(np.linalg.norm(xyz[index] - xyz[index - 1]))
        ori_step = _quat_angular_error_deg(quats[index - 1], quats[index])
        if pos_step > pos_thresh_m or ori_step > ori_thresh_deg:
            mask[index] = True
    return _repair_outlier_mask(mask)


def _savgol_axis(values: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    if len(values) < window:
        return values.copy()
    return savgol_filter(values, window_length=window, polyorder=polyorder, axis=0)


def _smooth_quaternions(quats: np.ndarray, window: int) -> np.ndarray:
    n = len(quats)
    if n == 0:
        return quats.copy()
    half = max(0, window // 2)
    smoothed = np.zeros_like(quats)
    for index in range(n):
        start = max(0, index - half)
        end = min(n, index + half + 1)
        chunk = quats[start:end].copy()
        reference = chunk[0]
        for chunk_index in range(len(chunk)):
            if np.dot(chunk[chunk_index], reference) < 0.0:
                chunk[chunk_index] = -chunk[chunk_index]
        average = chunk.mean(axis=0)
        norm = np.linalg.norm(average)
        smoothed[index] = average / norm if norm > 0.0 else reference
    return smoothed


def _clamp_position_steps(xyz: np.ndarray, max_step_m: float) -> np.ndarray:
    if max_step_m <= 0.0 or len(xyz) < 2:
        return xyz
    clamped = xyz.copy()
    for index in range(1, len(clamped)):
        delta = clamped[index] - clamped[index - 1]
        step = float(np.linalg.norm(delta))
        if step > max_step_m:
            clamped[index] = clamped[index - 1] + delta * (max_step_m / step)
    return clamped


def smooth_pose_arrays(
    xyz: np.ndarray,
    rpy_deg: np.ndarray,
    *,
    window: int,
    polyorder: int,
    pos_outlier_m: float,
    ori_outlier_deg: float,
    max_pos_step_m: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    quats = _rpy_deg_to_quats(rpy_deg)
    outlier_mask = _detect_pose_outliers(xyz, quats, pos_outlier_m, ori_outlier_deg)
    outlier_count = int(outlier_mask.sum())

    xyz_clean = _interpolate_outliers(xyz, outlier_mask)
    quats_clean = _interpolate_outliers(quats, outlier_mask)

    xyz_smooth = _savgol_axis(xyz_clean, window, polyorder)
    xyz_smooth = _clamp_position_steps(xyz_smooth, max_pos_step_m)
    quats_smooth = _smooth_quaternions(quats_clean, window)
    rpy_smooth = _quats_to_rpy_deg(quats_smooth)
    return xyz_smooth, rpy_smooth, outlier_count


def _rows_to_joint_array(rows: list[dict[str, str]]) -> np.ndarray:
    return np.array(
        [[float(row[field]) for field in JOINT_FIELDS] for row in rows],
        dtype=float,
    )


def _detect_joint_outliers(joints: np.ndarray, step_thresh_deg: float) -> np.ndarray:
    if step_thresh_deg <= 0.0 or len(joints) < 2:
        return np.zeros(len(joints), dtype=bool)
    step_deg = np.degrees(np.abs(np.diff(joints, axis=0)))
    mask = np.zeros(len(joints), dtype=bool)
    mask[1:] = step_deg.max(axis=1) > step_thresh_deg
    return _repair_outlier_mask(mask)


def _clamp_joint_steps(joints: np.ndarray, max_step_deg: float) -> np.ndarray:
    if max_step_deg <= 0.0 or len(joints) < 2:
        return joints
    max_step_rad = math.radians(max_step_deg)
    clamped = joints.copy()
    for index in range(1, len(clamped)):
        delta = clamped[index] - clamped[index - 1]
        delta = (delta + math.pi) % (2.0 * math.pi) - math.pi
        delta = np.clip(delta, -max_step_rad, max_step_rad)
        clamped[index] = clamped[index - 1] + delta
    return clamped


def smooth_joint_array(
    joints: np.ndarray,
    *,
    window: int,
    polyorder: int,
    joint_outlier_deg: float,
    max_joint_step_deg: float,
) -> tuple[np.ndarray, int]:
    outlier_mask = _detect_joint_outliers(joints, joint_outlier_deg)
    outlier_count = int(outlier_mask.sum())
    joints_clean = _interpolate_outliers(joints, outlier_mask)
    joints_unwrapped = np.unwrap(joints_clean, axis=0)
    joints_smooth = _savgol_axis(joints_unwrapped, window, polyorder)
    joints_smooth = _clamp_joint_steps(joints_smooth, max_joint_step_deg)
    return joints_smooth, outlier_count


def _apply_pose_to_rows(rows: list[dict[str, str]], xyz: np.ndarray, rpy_deg: np.ndarray) -> None:
    for index, row in enumerate(rows):
        row["x"] = f"{xyz[index, 0]:.6f}"
        row["y"] = f"{xyz[index, 1]:.6f}"
        row["z"] = f"{xyz[index, 2]:.6f}"
        row["roll_deg"] = f"{rpy_deg[index, 0]:.6f}"
        row["pitch_deg"] = f"{rpy_deg[index, 1]:.6f}"
        row["yaw_deg"] = f"{rpy_deg[index, 2]:.6f}"


def _apply_joints_to_rows(rows: list[dict[str, str]], joints: np.ndarray) -> None:
    for index, row in enumerate(rows):
        for joint_index, field in enumerate(JOINT_FIELDS, start=0):
            row[field] = f"{joints[index, joint_index]:.6f}"
