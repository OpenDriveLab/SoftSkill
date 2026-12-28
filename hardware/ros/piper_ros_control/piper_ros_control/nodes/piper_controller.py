"""Single-arm feedback and the optional startup reset for SoftSkill."""

import threading
import time
from dataclasses import dataclass, replace

import numpy as np
from geometry_msgs.msg import Pose
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Int32


@dataclass
class EndEffectorPose:
    """End effector pose data"""

    x: float = 0.0  # meters
    y: float = 0.0  # meters
    z: float = 0.0  # meters
    roll: float = 0.0  # degrees
    pitch: float = 0.0  # degrees
    yaw: float = 0.0  # degrees
    timestamp: float = 0.0


class PiperController(Node):
    def __init__(self, node_name, *, allow_reset=False):
        super().__init__(node_name)
        self._state_lock = threading.Lock()
        self._current_pose = EndEffectorPose()
        self.create_subscription(Pose, "/end_pose", self._pose_callback, 10)
        self._joints = None
        if allow_reset:
            self.create_subscription(JointState, "/joint_states", self._joint_callback, 10)
            self._joint_cmd_pub = self.create_publisher(JointState, "/joint_ctrl_single", 10)
            self._enable_pub = self.create_publisher(Bool, "/enable_flag", 10)
            self._move_speed_pub = self.create_publisher(Int32, "/move_speed", 10)

    def _joint_callback(self, msg):
        if len(msg.position) >= 6 and np.isfinite(msg.position[:6]).all():
            with self._state_lock:
                self._joints = list(msg.position[:6])

    def _pose_callback(self, msg: Pose):
        """Handle end-effector pose updates"""
        with self._state_lock:
            self._current_pose.x = msg.position.x
            self._current_pose.y = msg.position.y
            self._current_pose.z = msg.position.z

            # Simplified Quaternion to RPY (ZYX sequence)
            q = msg.orientation
            self._current_pose.roll = np.degrees(
                np.arctan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
            )

            # Clamp arcsin input to [-1, 1] to avoid NaN
            pitch_input = 2 * (q.w * q.y - q.z * q.x)
            pitch_input = np.clip(pitch_input, -1.0, 1.0)
            self._current_pose.pitch = np.degrees(np.arcsin(pitch_input))

            self._current_pose.yaw = np.degrees(
                np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            )

            self._current_pose.timestamp = time.time()

    def get_end_effector_pose(self):
        with self._state_lock:
            return replace(self._current_pose)

    def _command(self, joints):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [f"joint{i}" for i in range(1, 7)] + ["gripper"]
        msg.position = list(joints) + [0.05]
        self._joint_cmd_pub.publish(msg)

    def reset_home(self, speed):
        with self._state_lock:
            joints = self._joints
        if joints is None:
            raise RuntimeError("Missing /joint_states feedback. Arm reset cancelled.")
        self._enable_pub.publish(Bool(data=True))
        self._command(joints)
        self._move_speed_pub.publish(Int32(data=max(1, min(100, int(speed)))))
        time.sleep(1.0)
        self._command([0.0] * 6)
