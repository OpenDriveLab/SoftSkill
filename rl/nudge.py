"""Bounded keyboard translation of the Piper link6 origin in the robot base frame."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from data_collection.core.config import ROOT

# Robot base frame: x forward, y left, z up.
NUDGE_KEYS = {
    "i": np.array([1.0, 0.0, 0.0]),
    "k": np.array([-1.0, 0.0, 0.0]),
    "j": np.array([0.0, 1.0, 0.0]),
    "l": np.array([0.0, -1.0, 0.0]),
    "u": np.array([0.0, 0.0, 1.0]),
    "o": np.array([0.0, 0.0, -1.0]),
}

# Commands and replay use float32; decimal URDF bounds use float64. Snap only
# sub-microradian round-trip noise onto the exact bound before segment scaling.
JOINT_BOUND_EPS_RAD = 1e-6


class NudgePulseSmoother:
    """Spread each keyboard displacement across three control ticks without changing its sum.

    Repeated keys reach steady speed after two ticks. On a direction change, the tail
    of the old key and the head of the new key overlap, so the IK input does not jump in one tick.
    One-shot taps still deliver their full requested displacement even after the key is released.
    """

    _WEIGHTS = np.array([0.25, 0.5, 0.25], dtype=np.float64)

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._tail = np.zeros((2, 3), dtype=np.float64)

    def step(self, displacement: np.ndarray | None = None) -> np.ndarray:
        move = (
            np.zeros(3, dtype=np.float64)
            if displacement is None
            else np.asarray(displacement, dtype=np.float64)
        )
        if move.shape != (3,) or not np.all(np.isfinite(move)):
            raise ValueError("nudge displacement must be a finite xyz vector")
        current = self._tail[0].copy() + self._WEIGHTS[0] * move
        self._tail[0] = self._tail[1] + self._WEIGHTS[1] * move
        self._tail[1] = self._WEIGHTS[2] * move
        return current


class NudgeTargetTracker:
    """Retain accepted Cartesian progress while bounding the lead over real feedback."""

    def __init__(self, max_lead_m: float = 0.01) -> None:
        if not np.isfinite(max_lead_m) or max_lead_m <= 0:
            raise ValueError("Manual target lead must be finite and positive")
        self.max_lead_m = float(max_lead_m)
        self.reset()

    def reset(self) -> None:
        self.target_xyz = None
        self.direction = None

    def request(self, measured_xyz, increment) -> np.ndarray:
        actual, step = np.asarray(measured_xyz, float), np.asarray(increment, float)
        if actual.shape != (3,) or step.shape != (3,) or not np.isfinite([actual, step]).all():
            raise ValueError("Expected finite measured xyz and Cartesian increment")
        length = float(np.linalg.norm(step))
        if length < 1e-12:
            self.reset()
            return np.zeros(3)
        direction = step / length
        reference = self.target_xyz
        if reference is None or self.direction is None or self.direction @ direction < 0.8:
            reference = actual
        lead = reference + step - actual
        # Tracking overshoot must never turn a held backward key into a forward goal.
        if lead @ direction <= 0:
            lead = step.copy()
        # Do not turn a previous lateral error into a new sideways command.
        lead = float(lead @ direction) * direction
        lead *= min(1.0, self.max_lead_m / max(float(np.linalg.norm(lead)), 1e-12))
        self.direction = direction
        return lead

    def accept(self, target_xyz) -> None:
        target = np.asarray(target_xyz, float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Expected a finite accepted Cartesian target")
        self.target_xyz = target.copy()


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (
        np.cos(roll),
        np.sin(roll),
        np.cos(pitch),
        np.sin(pitch),
        np.cos(yaw),
        np.sin(yaw),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s, v = np.cos(angle), np.sin(angle), 1.0 - np.cos(angle)
    return np.array(
        [
            [c + x * x * v, x * y * v - z * s, x * z * v + y * s],
            [y * x * v + z * s, c + y * y * v, y * z * v - x * s],
            [z * x * v - y * s, z * y * v + x * s, c + z * z * v],
        ]
    )


class PiperTranslationIK:
    def __init__(self, urdf_path: str) -> None:
        from scipy.optimize import lsq_linear

        self._least_squares = lsq_linear
        root = ET.parse(urdf_path).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}
        self._chain = []
        limits = []
        for name in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"):
            joint = joints[name]
            origin = joint.find("origin")
            xyz = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
            axis = np.array([float(v) for v in joint.find("axis").get("xyz").split()])
            transform = np.eye(4)
            transform[:3, :3] = _rpy_matrix(*rpy)
            transform[:3, 3] = xyz
            self._chain.append((transform, axis / np.linalg.norm(axis)))
            limit = joint.find("limit")
            if limit is None:
                raise ValueError(f"{name}: joint limits are required for keyboard control")
            limits.append([float(limit.get("lower")), float(limit.get("upper"))])
        self.lower, self.upper = np.asarray(limits, dtype=np.float64).T
        if not np.isfinite(limits).all() or np.any(self.lower >= self.upper):
            raise ValueError("Invalid joint limits in Piper URDF")

    def fk_pose(self, joints: np.ndarray) -> np.ndarray:
        pose = np.eye(4)
        for (origin, axis), q in zip(self._chain, np.asarray(joints, dtype=np.float64)[:6], strict=True):
            rot = np.eye(4)
            rot[:3, :3] = _axis_angle(axis, q)
            pose = pose @ origin @ rot
        return pose

    def fk_xyz(self, joints: np.ndarray) -> np.ndarray:
        return self.fk_pose(joints)[:3, 3]

    def pose_jacobian(self, joints: np.ndarray) -> np.ndarray:
        pose, origins, axes = np.eye(4), [], []
        for (origin, axis), q in zip(self._chain, joints, strict=True):
            pose = pose @ origin
            origins.append(pose[:3, 3].copy())
            axes.append(pose[:3, :3] @ axis)
            rotation = np.eye(4)
            rotation[:3, :3] = _axis_angle(axis, q)
            pose = pose @ rotation
        return np.stack(
            [
                np.r_[np.cross(axis, pose[:3, 3] - origin), axis]
                for origin, axis in zip(origins, axes, strict=True)
            ],
            axis=1,
        )

    def bounded_target(self, anchor: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
        """Shorten the entire joint segment together before any joint exceeds its range."""
        anchor, target = np.asarray(anchor, dtype=float)[:6], np.asarray(target, dtype=float)[:6]
        if (
            anchor.shape != (6,)
            or target.shape != (6,)
            or not np.isfinite(anchor).all()
            or not np.isfinite(target).all()
        ):
            raise ValueError("Cannot bound a nonfinite or incomplete joint target")
        base = np.clip(anchor, self.lower, self.upper)
        target = np.where(
            (target < self.lower) & (target >= self.lower - JOINT_BOUND_EPS_RAD), self.lower, target
        )
        target = np.where(
            (target > self.upper) & (target <= self.upper + JOINT_BOUND_EPS_RAD), self.upper, target
        )
        delta = target - base
        fractions = np.ones(6)
        positive, negative = delta > 0, delta < 0
        fractions[positive] = (self.upper[positive] - base[positive]) / delta[positive]
        fractions[negative] = (self.lower[negative] - base[negative]) / delta[negative]
        fraction = float(np.clip(np.min(fractions), 0, 1))
        return np.clip(base + fraction * delta, self.lower, self.upper), fraction

    def solve_translation(self, measured: np.ndarray, displacement: np.ndarray) -> NudgeSolution:
        """Bounded Cartesian IK from feedback with a configured wrist rotation budget.

        Every candidate is checked with nonlinear FK, including intermediate points.
        Direction priority permits bounded lateral error for greater forward progress.
        Failed directions return a hold target and never an unchecked joint increment.
        """
        actual = np.asarray(measured, dtype=float)[:6]
        dx = np.asarray(displacement, dtype=float)
        if (
            actual.shape != (6,)
            or dx.shape != (3,)
            or not np.isfinite(actual).all()
            or not np.isfinite(dx).all()
        ):
            raise ValueError("Expected finite measured joints and xyz displacement")
        max_joint_step = 0.05
        rotation_tolerance = 0.0001  # radians
        direction_max_angle_deg = 30.0
        path_rotation_tolerance = max(0.002, rotation_tolerance)
        hold = np.clip(actual, self.lower, self.upper)
        if np.any(actual < self.lower - 0.002) or np.any(actual > self.upper + 0.002):
            return NudgeSolution(hold, 0.0, "feedback_outside_limits")
        size = float(np.linalg.norm(dx))
        if size < 1e-8:
            return NudgeSolution(hold, 0.0, "zero_displacement")
        base_pose = self.fk_pose(actual)
        lower = np.maximum(self.lower, actual - max_joint_step)
        upper = np.minimum(self.upper, actual + max_joint_step)
        direction = dx / size
        # Rotation rows have units of metres/radian to balance the pose task.
        weights = np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1])
        directional_options = []
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
            if scale * size < 2e-5:
                break
            goal_xyz = base_pose[:3, 3] + scale * dx
            q = hold.copy()
            for _ in range(10):
                pose = self.fk_pose(q)
                desired_rotation = base_pose[:3, :3]
                error = np.r_[goal_xyz - pose[:3, 3], _rotation_error(desired_rotation, pose[:3, :3])]
                if np.linalg.norm(error[:3]) <= 1e-6 and np.linalg.norm(error[3:]) <= 1e-5:
                    break
                jac = self.pose_jacobian(q)
                low, high, penalty = lower - q, upper - q, 1e-4 * np.eye(6)
                # Strictly positive bound widths; trust region is the whole per-tick step cap.
                matrix = np.vstack([weights[:, None] * jac, penalty])
                result = self._least_squares(
                    matrix,
                    np.r_[weights * error, np.zeros(penalty.shape[0])],
                    bounds=(low, high),
                    method="bvls",
                    tol=1e-9,
                    max_iter=30,
                )
                increment = result.x
                q = np.clip(q + increment[:6], lower, upper)
                if np.linalg.norm(increment) < 1e-7:
                    break
            achieved = self.fk_pose(q)
            moved = achieved[:3, 3] - base_pose[:3, 3]
            tolerance = max(2e-5, scale * size * 0.03)
            rotation_ok = _rotation_angle(base_pose[:3, :3], achieved[:3, :3]) <= rotation_tolerance
            if (
                np.linalg.norm(moved - scale * dx) > tolerance
                or moved @ direction < 0.8 * scale * size
                or not rotation_ok
            ):
                approximate = self._directional_candidate(
                    actual, q, base_pose, direction, size, rotation_tolerance, direction_max_angle_deg
                )
                if approximate is not None:
                    directional_options.append(approximate)
                continue
            good_path = True
            for alpha in (0.25, 0.5, 0.75):
                pose = self.fk_pose(actual + alpha * (q - actual))
                move = pose[:3, 3] - base_pose[:3, 3]
                cross = move - (move @ direction) * direction
                cross_limit = max(5e-5, scale * size * 0.08)
                rotation_ok = _rotation_angle(base_pose[:3, :3], pose[:3, :3]) <= path_rotation_tolerance
                if np.linalg.norm(cross) > cross_limit or move @ direction < -2e-5 or not rotation_ok:
                    good_path = False
                    break
            if good_path:
                exact = NudgeSolution(q, scale, "ok" if scale == 1 else "reduced")
                if scale == 1:
                    return exact
                directional_options.append(exact)
            approximate = self._directional_candidate(
                actual, q, base_pose, direction, size, rotation_tolerance, direction_max_angle_deg
            )
            if approximate is not None:
                directional_options.append(approximate)
        if directional_options:
            return max(
                directional_options,
                key=lambda candidate: float((self.fk_xyz(candidate.target) - base_pose[:3, 3]) @ direction),
            )
        return NudgeSolution(hold, 0.0, "direction_unreachable")

    def _directional_candidate(
        self, actual, candidate, base_pose, direction, size, rotation_tolerance, max_angle_deg
    ):
        """Accept bounded approximate progress only inside the requested forward cone."""
        tangent = float(np.tan(np.radians(max_angle_deg)))
        minimum_progress = min(2e-5, 0.1 * size)
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            target = np.clip(actual + fraction * (candidate - actual), self.lower, self.upper)
            end_pose = self.fk_pose(target)
            delta = end_pose[:3, 3] - base_pose[:3, 3]
            advance = float(delta @ direction)
            sideways = float(np.linalg.norm(delta - advance * direction))
            if (
                advance < minimum_progress
                or sideways > tangent * advance
                or np.linalg.norm(delta) > size + 2e-5
                or _rotation_angle(base_pose[:3, :3], end_pose[:3, :3]) > rotation_tolerance
            ):
                continue
            previous_advance, good_path = 0.0, True
            for alpha in (0.25, 0.5, 0.75, 1.0):
                pose = self.fk_pose(actual + alpha * (target - actual))
                move = pose[:3, 3] - base_pose[:3, 3]
                forward = float(move @ direction)
                lateral = float(np.linalg.norm(move - forward * direction))
                if (
                    forward < previous_advance - 2e-6
                    or lateral > tangent * max(forward, 0) + 2e-6
                    or _rotation_angle(base_pose[:3, :3], pose[:3, :3]) > max(0.002, rotation_tolerance)
                ):
                    good_path = False
                    break
                previous_advance = forward
            if good_path:
                return NudgeSolution(target, min(1.0, advance / size), "direction_approx")
        return None


@dataclass(frozen=True)
class NudgeSolution:
    target: np.ndarray
    scale: float
    reason: str


def _rotation_error(desired: np.ndarray, actual: np.ndarray) -> np.ndarray:
    relative = desired @ actual.T
    return 0.5 * np.array(
        [relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0], relative[1, 0] - relative[0, 1]]
    )


def _rotation_angle(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(first.T @ second) - 1) / 2, -1, 1)))


class ContactNudge:
    """Apply measured-pose corrections to the active and outstanding action chunks."""

    def __init__(self):
        urdf = ROOT / "third_party/piper_ros/piper_description/urdf/piper_description.urdf"
        self.ik = PiperTranslationIK(str(urdf))
        self.smoother = NudgePulseSmoother()
        self.tracker = NudgeTargetTracker()
        self.pending = set()
        self.offset = np.zeros(6)
        self.query_offset = np.zeros(6)

    def press(self, keys):
        # Terminal repeat can send several copies within one 10 Hz tick.
        self.pending.update(key for key in keys if key in NUDGE_KEYS)

    def begin_query(self):
        # The new observation already reflects earlier corrections.
        self.query_offset.fill(0)

    def replace_plan(self, phase_changed):
        if phase_changed:
            self.pending.clear()
            self.smoother.reset()
            self.tracker.reset()
            self.query_offset.fill(0)
        self.offset[:] = self.query_offset

    def step(self, planned, measured, feedback_age, anchor):
        request = sum((NUDGE_KEYS[k] for k in self.pending), np.zeros(3)) * 0.005
        self.pending.clear()
        pulse = self.smoother.step(request)
        if np.any(pulse):
            if not 0 <= feedback_age <= 0.25:
                raise RuntimeError("Stale joint feedback during manual correction. Ending episode.")
            displacement = self.tracker.request(self.ik.fk_xyz(measured), pulse)
            solution = self.ik.solve_translation(measured, displacement)
            target, _ = self.ik.bounded_target(anchor, solution.target)
            if solution.scale > 0:
                self.tracker.accept(self.ik.fk_xyz(target))
            else:
                self.smoother.reset()
                self.tracker.reset()
                print(f"Manual movement limited: {solution.reason}", flush=True)
            # Replace this pose, then translate the remaining plan by the same joint delta.
            shift = target - planned
            self.query_offset += shift - self.offset
            self.offset[:] = shift
        else:
            self.tracker.reset()
        return planned + self.offset, bool(np.any(np.abs(self.offset) > 1e-6))
