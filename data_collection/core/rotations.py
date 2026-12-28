"""Minimal tf_transformations replacements (no transforms3d dependency)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R


def quaternion_from_euler(
    ai: float, aj: float, ak: float, axes: str = "sxyz"
) -> tuple[float, float, float, float]:
    if axes != "sxyz":
        raise ValueError(f"Only axes='sxyz' is supported, got {axes!r}")
    q = R.from_euler("xyz", [ai, aj, ak]).as_quat()
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def euler_from_quaternion(quaternion, axes: str = "sxyz") -> tuple[float, float, float]:
    if axes != "sxyz":
        raise ValueError(f"Only axes='sxyz' is supported, got {axes!r}")
    arr = np.asarray(quaternion, dtype=float).ravel()
    if arr.size != 4:
        raise ValueError(f"Quaternion must have 4 elements, got shape {np.asarray(quaternion).shape}")
    qx, qy, qz, qw = arr
    rpy = R.from_quat([qx, qy, qz, qw]).as_euler("xyz")
    return float(rpy[0]), float(rpy[1]), float(rpy[2])
