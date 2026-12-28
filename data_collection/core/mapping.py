"""Map right-controller poses to Piper joint6 in metres and degrees."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .config import CONFIG, ROOT

EULER_ORDER = "xyz"  # Piper output and legacy calibration input


def rpy_deg_to_matrix(roll, pitch, yaw) -> np.ndarray:
    return Rotation.from_euler(EULER_ORDER, [roll, pitch, yaw], degrees=True).as_matrix()


def matrix_to_rpy_deg(matrix: np.ndarray) -> list[float]:
    return Rotation.from_matrix(matrix).as_euler(EULER_ORDER, degrees=True).astype(float).tolist()


def controller_rotation(angles):
    """The sender transmits X, Y, Z components, applied in extrinsic Z, X, Y order."""
    return Rotation.from_euler("zxy", np.asarray(angles)[..., [2, 0, 1]], degrees=True)


def piper_home():
    """Match the IK solver's ee frame, fixed at joint6 with identity offset."""
    import pinocchio as pin

    urdf = ROOT / "third_party/piper_ros/piper_description/urdf/piper_description.urdf"
    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    pin.forwardKinematics(model, data, np.zeros(model.nq))
    ee = data.oMi[model.getJointId("joint6")]
    return ee.translation.copy(), ee.rotation.copy()


def dock_calibration(samples):
    """Return a session transform for a stationary window, or None while moving."""
    samples = np.asarray(samples, dtype=float)
    positions = samples[:, :3]
    rotations = controller_rotation(samples[:, 3:])
    p0 = positions.mean(axis=0)
    r0 = rotations.mean()
    if np.linalg.norm(positions - p0, axis=1).max() > 0.003 or (
        r0.inv() * rotations
    ).magnitude().max() > np.deg2rad(1):
        return None

    mount = json.loads((CONFIG / "vr_mount.json").read_text(encoding="utf-8"))
    rx, tx = np.asarray(mount["R_X"]), np.asarray(mount["t_X_m"])
    home_p, home_r = piper_home()
    # At the dock, Y R0 X = R_home. Negating Y accounts for the sender's
    # left-handed position axes. Rotate the tool offset with the controller.
    ry = home_r @ rx.T @ r0.as_matrix().T
    g = -ry
    ty = home_p - g @ p0 - ry @ r0.as_matrix() @ tx
    return {
        "mount": mount["id"],
        "vr_euler_order": "zxy",
        "dock_position_m": p0.tolist(),
        "dock_rotation": r0.as_matrix().tolist(),
        "home_xyz_rpy_deg": home_p.tolist() + matrix_to_rpy_deg(home_r),
        "R_X": rx.tolist(),
        "t_X_m": tx.tolist(),
        "R_Y": ry.tolist(),
        "G": g.tolist(),
        "t_Y_m": ty.tolist(),
    }


def vr_pose_to_arm_pose(vr_xyz_rpy_deg, calib: dict) -> list[float]:
    """Map a single VR pose [x,y,z,roll,pitch,yaw(deg)] to arm [x,y,z,roll,pitch,yaw(deg)]."""
    R_Y = np.array(calib["R_Y"])
    R_X = np.array(calib["R_X"])
    t_X = np.array(calib["t_X_m"])
    G = np.array(calib["G"])
    t_Y = np.array(calib["t_Y_m"])

    vr_t = np.array(vr_xyz_rpy_deg[:3], dtype=float)
    angles = vr_xyz_rpy_deg[3:6]
    if calib.get("vr_euler_order") == "zxy":
        vr_R = controller_rotation(angles).as_matrix()
    else:
        vr_R = rpy_deg_to_matrix(*angles)

    arm_R = R_Y @ vr_R @ R_X
    arm_t = R_Y @ (vr_R @ t_X) + G @ vr_t + t_Y
    return arm_t.tolist() + matrix_to_rpy_deg(arm_R)


def load_calibration(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    transform = data["calibration"]
    for key in ("R_Y", "R_X", "G", "t_X_m", "t_Y_m"):
        value = np.asarray(transform[key], dtype=float)
        expected = (3,) if key.startswith("t_") else (3, 3)
        if value.shape != expected or not np.isfinite(value).all():
            raise ValueError(f"{key} must be finite with shape {expected}")
        transform[key] = value.tolist()
    return transform
