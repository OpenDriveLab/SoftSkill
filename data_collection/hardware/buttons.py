"""ROS2 node that tracks left-controller workflow button press counts."""

from __future__ import annotations

import time
from threading import Lock

from rclpy.node import Node
from std_msgs.msg import String

_BUTTON_DEBOUNCE_S = 0.25


class VRLeftWorkflowButtonTracker(Node):
    """Counts left side / trigger / X / Y presses for both VR and Manus recording."""

    def __init__(self) -> None:
        super().__init__("vr_left_workflow_button_tracker")
        self._lock = Lock()
        self._left_side_press_count = 0
        self._left_side_is_pressed = False
        self._left_side_last_event_s = 0.0
        self._left_front_press_count = 0
        self._left_front_is_pressed = False
        self._left_front_last_event_s = 0.0
        self._x_save_press_count = 0
        self._x_is_pressed = False
        self._y_discard_press_count = 0
        self._y_is_pressed = False

        self.create_subscription(String, "/vr_left_side_button", self._left_side_callback, 10)
        self.create_subscription(String, "/vr_left_front_button", self._left_front_callback, 10)
        self.create_subscription(String, "/vr_x_button", self._x_button_callback, 10)
        self.create_subscription(String, "/vr_y_button", self._y_button_callback, 10)

    def _register_press(self, *, count_attr: str, pressed_attr: str, last_event_attr: str) -> None:
        now = time.monotonic()
        last_event = getattr(self, last_event_attr)
        if now - last_event < _BUTTON_DEBOUNCE_S:
            setattr(self, pressed_attr, True)
            return
        setattr(self, count_attr, getattr(self, count_attr) + 1)
        setattr(self, last_event_attr, now)
        setattr(self, pressed_attr, True)

    def _left_side_callback(self, msg: String) -> None:
        text = msg.data.strip()
        # Left grip often publishes LG=T without LG=F, so count debounced presses instead of hold edges.
        if text == "LG=T":
            with self._lock:
                self._register_press(
                    count_attr="_left_side_press_count",
                    pressed_attr="_left_side_is_pressed",
                    last_event_attr="_left_side_last_event_s",
                )
        elif text == "LG=F":
            with self._lock:
                self._left_side_is_pressed = False

    def _left_front_callback(self, msg: String) -> None:
        text = msg.data.strip()
        if text == "LT=T":
            with self._lock:
                if not self._left_front_is_pressed:
                    now = time.monotonic()
                    if now - self._left_front_last_event_s >= _BUTTON_DEBOUNCE_S:
                        self._left_front_press_count += 1
                        self._left_front_last_event_s = now
                self._left_front_is_pressed = True
        elif text == "LT=F":
            with self._lock:
                self._left_front_is_pressed = False

    def _x_button_callback(self, msg: String) -> None:
        text = msg.data.strip()
        if text == "X=T":
            with self._lock:
                if not self._x_is_pressed:
                    self._x_save_press_count += 1
                self._x_is_pressed = True
        elif text == "X=F":
            with self._lock:
                self._x_is_pressed = False

    def _y_button_callback(self, msg: String) -> None:
        text = msg.data.strip()
        if text == "Y=T":
            with self._lock:
                if not self._y_is_pressed:
                    self._y_discard_press_count += 1
                self._y_is_pressed = True
        elif text == "Y=F":
            with self._lock:
                self._y_is_pressed = False

    def get_side_press_count(self) -> int:
        with self._lock:
            return self._left_side_press_count

    def get_front_press_count(self) -> int:
        with self._lock:
            return self._left_front_press_count

    def get_x_save_press_count(self) -> int:
        with self._lock:
            return self._x_save_press_count

    def get_y_discard_press_count(self) -> int:
        with self._lock:
            return self._y_discard_press_count
