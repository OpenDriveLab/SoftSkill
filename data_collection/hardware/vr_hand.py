from __future__ import annotations

import threading
import time
from argparse import Namespace
from collections.abc import Sequence

from .manus import air_channel_names, make_soft_hand_frame
from .serial_io import SerialSender

DEFAULT_PORT = "/dev/ttyUSB0"
DEFAULT_BAUDRATE = 115200
GESTURE_NAME_TO_CODE = {"default": 0, "recover": 0, "fist": 1, "pinch": 2, "lateral": 3}


def gesture_code_from_hand_frame(hand_frame: dict | None) -> int:
    if hand_frame is None:
        return 0
    actions = hand_frame.get("actions") or {}
    gesture_name = str(actions.get("gesture", "default")).strip().lower()
    return GESTURE_NAME_TO_CODE.get(gesture_name, 0)


def build_vr_soft_hand_args(
    *,
    port: str = DEFAULT_PORT,
    baudrate: int = DEFAULT_BAUDRATE,
    dry_run: bool = False,
) -> Namespace:
    return Namespace(port=port, baudrate=baudrate, dry_run=dry_run)


def _empty_target_angles() -> dict[str, float]:
    return {name: 0.0 for name in air_channel_names()}


class VRSoftHandSyncController:
    """Drop-in replacement for ManusSoftHandSyncController using VR right-controller buttons."""

    def __init__(
        self,
        args: Namespace,
        vr_node=None,
        *,
        gesture_sequences: dict[int, Sequence[tuple[str, float]]],
    ):
        self.args = args
        self.vr_node = vr_node
        seq = gesture_sequences
        self._recover_actions: list[tuple[str, float]] = list(seq[0])
        self._fist_actions: list[tuple[str, float]] = list(seq.get(1, ()))
        self._pinch_actions: list[tuple[str, float]] = list(seq.get(2, ()))
        self._lateral_actions: list[tuple[str, float]] = list(seq.get(3, ()))
        self._serial_comm: SerialSender | None = None
        self._last_error: str | None = None
        self._last_loop_time: float | None = None
        self._last_tick_unix_s: float | None = None
        self._last_message = ""
        self._active_gesture: str | None = None
        self._last_trigger_pressed = False
        self._last_side_pressed = False
        self._last_a_pressed = False
        self._action_lock = threading.Lock()
        self._sequence_thread: threading.Thread | None = None
        self._sequence_generation = 0

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def last_manus_recv_unix_s(self) -> float | None:
        return self._last_tick_unix_s

    def set_vr_node(self, vr_node) -> None:
        self.vr_node = vr_node

    def initialize(self) -> bool:
        try:
            if self.args.dry_run:
                print(f"[INFO] VR soft-hand dry-run ready (port={self.args.port}, serial disabled)")
                return True

            self._serial_comm = SerialSender(
                port=self.args.port,
                baudrate=int(self.args.baudrate),
            )
            self._send_recover(force=True, blocking=True)
            print(f"[INFO] VR soft-hand control ready (port={self.args.port}, baudrate={self.args.baudrate})")
            return True
        except Exception as exc:
            self._last_error = str(exc)
            print(f"[ERROR] VR soft-hand init failed: {exc}")
            return False

    def reset_open(self, hold_seconds: float = 1.0) -> None:
        hold_seconds = max(0.0, float(hold_seconds))
        print(f"[INFO] VR soft-hand reset-open (recover) for {hold_seconds:g}s")
        self._send_recover(force=True)
        if hold_seconds <= 0.0:
            return
        deadline = time.time() + hold_seconds
        while time.time() < deadline:
            time.sleep(min(0.05, max(0.0, deadline - time.time())))

        self._active_gesture = None
        self._last_trigger_pressed = False
        self._last_side_pressed = False
        self._last_a_pressed = False

    def tick(self, timestamp_unix_s: float | None = None) -> dict | None:
        if self._last_error:
            raise RuntimeError(self._last_error)
        loop_start = float(timestamp_unix_s if timestamp_unix_s is not None else time.time())
        loop_dt = 0.0 if self._last_loop_time is None else max(0.0, loop_start - self._last_loop_time)
        self._last_loop_time = loop_start
        self._last_tick_unix_s = loop_start
        if self.vr_node is None:
            return self._make_snapshot(loop_start, dt=loop_dt)

        self._update_gestures(*self.vr_node.gesture_buttons())
        return self._make_snapshot(loop_start, dt=loop_dt)

    def _make_snapshot(self, loop_start: float, *, dt: float) -> dict:
        actions = {name: "hold" for name in air_channel_names()}
        actions["gesture"] = self._active_gesture or "default"
        return make_soft_hand_frame(
            timestamp_unix_s=loop_start,
            dt=dt,
            hand_data=[0.0] * 20,
            target_angles=_empty_target_angles(),
            servos=[0, 0],
            message=self._last_message,
            actions=actions,
        )

    def _update_gestures(
        self,
        trigger_pressed: bool,
        side_pressed: bool,
        a_pressed: bool,
    ) -> None:
        if trigger_pressed and not self._last_trigger_pressed:
            self._toggle_gesture("fist", self._fist_actions)

        if side_pressed and not self._last_side_pressed:
            self._toggle_gesture("pinch", self._pinch_actions)

        if a_pressed and not self._last_a_pressed:
            self._toggle_gesture("lateral", self._lateral_actions)

        self._last_trigger_pressed = trigger_pressed
        self._last_side_pressed = side_pressed
        self._last_a_pressed = a_pressed

    def _toggle_gesture(self, gesture: str, actions: Sequence[tuple[str, float]]) -> None:
        if not actions:
            print(f"No action configured for {gesture}.")
            return
        if self._active_gesture == gesture:
            self._send_recover(force=True)
        else:
            self._run_action_sequence(actions, gesture)

    def _send_message(self, message: str) -> bool:
        if not message:
            return False
        if self.args.dry_run:
            self._last_message = message
            print(f"[DRY-RUN] soft-hand message: {message}")
            return True
        if self._serial_comm is None:
            return False
        self._serial_comm.send_data(message)
        self._last_message = message
        return True

    def _cancel_sequence(self) -> None:
        with self._action_lock:
            self._sequence_generation += 1
            thread = self._sequence_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.05)

    def _run_action_sequence(self, actions: Sequence[tuple[str, float]], gesture: str) -> None:
        self._cancel_sequence()
        with self._action_lock:
            generation = self._sequence_generation
        self._active_gesture = gesture

        def worker() -> None:
            for message, delay_s in actions:
                if generation != self._sequence_generation:
                    return
                try:
                    self._send_message(message)
                except Exception as exc:
                    self._last_error = f"Serial write failed: {exc}"
                    return
                if delay_s > 0.0:
                    time.sleep(delay_s)

        thread = threading.Thread(target=worker, name=f"vr-soft-hand-{gesture}", daemon=True)
        with self._action_lock:
            self._sequence_thread = thread
        thread.start()

    def _send_recover(self, *, force: bool = False, blocking: bool = False) -> None:
        del force
        self._cancel_sequence()
        self._active_gesture = None
        # Match dualcam inference recover sequence (GESTURE_SEQUENCES[0]).
        if blocking:
            for message, delay_s in self._recover_actions:
                self._send_message(message)
                if delay_s > 0.0:
                    time.sleep(delay_s)
            return
        self._run_action_sequence(self._recover_actions, "recover")
        self._active_gesture = None

    def close(self) -> None:
        try:
            self._send_recover(force=True, blocking=True)
        except Exception as exc:
            print(f"[WARN] Failed to recover soft hand on shutdown: {exc}")
        if self._serial_comm is not None:
            try:
                self._serial_comm.close()
            except Exception:
                pass
            self._serial_comm = None
        print("[INFO] VR soft-hand control stopped.")
