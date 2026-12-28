"""Right controller samples and button edges for both recording modes."""

import time
from functools import partial
from threading import Lock

from rclpy.node import Node
from std_msgs.msg import String


class VRInputManager(Node):
    def __init__(self):
        super().__init__("vr_input_manager")
        self._lock = Lock()
        self._latest_pose = (None, None)
        topics = {"RT": "right_front", "RG": "right_side", "A": "a", "B": "b"}
        self._pressed = dict.fromkeys(topics, False)
        self.create_subscription(String, "/right_arm/vr_pose", self._pose_callback, 100)
        for key, topic in topics.items():
            self.create_subscription(String, f"/vr_{topic}_button", partial(self._button_callback, key), 10)

    def _pose_callback(self, msg):
        with self._lock:
            self._latest_pose = (msg.data, time.time())

    def _button_callback(self, key, msg):
        value = msg.data.strip()
        if value not in (f"{key}=T", f"{key}=F"):
            return
        pressed = value.endswith("=T")
        with self._lock:
            self._pressed[key] = pressed

    def take_pose(self):
        # Consume each message at most once so that a disconnect triggers
        # the recorder's bounded hold policy even for a stationary controller.
        with self._lock:
            sample = self._latest_pose
            self._latest_pose = (None, None)
            return sample

    def gesture_buttons(self):
        with self._lock:
            return tuple(self._pressed[k] for k in ("RT", "RG", "A"))
