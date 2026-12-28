from __future__ import annotations

import time
from argparse import Namespace
from pathlib import Path

from . import glove_mapping

DEFAULT_BAUDRATE = glove_mapping.DEFAULT_BAUDRATE
DEFAULT_PORT = "/dev/ttyUSB0"


def build_manus_args(
    *,
    port: str = DEFAULT_PORT,
    baudrate: int = DEFAULT_BAUDRATE,
    hand: str = "right",
    calibration: str | Path | None = None,
    deadband_degrees: float | None = None,
    max_inflate_seconds: float | None = None,
    max_deflate_seconds: float | None = None,
    max_inflate_seconds_per_finger: str | None = None,
    max_deflate_seconds_per_finger: str | None = None,
    extra_deflate_at_open_seconds: float | None = None,
    open_angle_threshold_degrees: float | None = None,
    loop_hz: float | None = None,
    dry_run: bool = False,
    simulate: bool = False,
    verbose: bool = False,
) -> Namespace:
    module = glove_mapping
    if calibration is None:
        calibration_value = None
    elif not str(calibration).strip():
        calibration_value = None
    else:
        calibration_value = str(calibration)
    values = {
        "port": port,
        "baudrate": baudrate,
        "hand": hand,
        "calibration": calibration_value,
        "deadband_degrees": deadband_degrees
        if deadband_degrees is not None
        else module.DEFAULT_DEADBAND_DEGREES,
        "max_inflate_seconds": max_inflate_seconds
        if max_inflate_seconds is not None
        else module.DEFAULT_MAX_INFLATE_SECONDS,
        "max_deflate_seconds": max_deflate_seconds
        if max_deflate_seconds is not None
        else module.DEFAULT_MAX_DEFLATE_SECONDS,
        "max_inflate_seconds_per_finger": max_inflate_seconds_per_finger,
        "max_deflate_seconds_per_finger": max_deflate_seconds_per_finger,
        "extra_deflate_at_open_seconds": (
            extra_deflate_at_open_seconds
            if extra_deflate_at_open_seconds is not None
            else module.DEFAULT_EXTRA_DEFLATE_AT_OPEN_SECONDS
        ),
        "open_angle_threshold_degrees": (
            open_angle_threshold_degrees
            if open_angle_threshold_degrees is not None
            else module.DEFAULT_OPEN_ANGLE_THRESHOLD_DEGREES
        ),
        "loop_hz": loop_hz if loop_hz is not None else module.DEFAULT_LOOP_HZ,
        "status_interval": 1.0,
        "dry_run": dry_run,
        "simulate": simulate,
        "verbose": verbose,
        "duration": None,
    }
    return Namespace(**values)


def make_soft_hand_frame(
    *,
    timestamp_unix_s: float,
    dt: float,
    hand_data,
    target_angles,
    servos,
    message: str,
    actions,
) -> dict:
    """Per-tick snapshot shared by the two hand controllers."""
    return {
        "timestamp_unix_s": round(float(timestamp_unix_s), 6),
        "dt": round(float(dt), 6),
        "manus": [float(value) for value in hand_data],
        "target_angles": {name: float(value) for name, value in target_angles.items()},
        "servos": [int(servos[0]), int(servos[1])],
        "actions": dict(actions),
        "message": message,
    }


def air_channel_names() -> list[str]:
    return [channel.name for channel in glove_mapping.AIR_CHANNELS]


class ManusSoftHandSyncController:
    """Synchronous Manus -> soft hand control for frame-locked recording."""

    def __init__(self, args: Namespace):
        self.args = args
        self._module = glove_mapping
        self._reader = None
        self._sender = None
        self._calibration = None
        self._channel_states = None
        self._previous_angles = None
        self._initial_angles_in = None
        self._initial_angles_out = None
        self._last_loop_time: float | None = None
        self._last_servo_values = None
        self._max_inflate_seconds_per_finger = None
        self._max_deflate_seconds_per_finger = None
        self._last_error: str | None = None
        self._live_control_enabled = True
        self._last_manus_recv_unix_s: float | None = None

    @property
    def live_control_enabled(self) -> bool:
        return self._live_control_enabled

    def set_live_control(self, enabled: bool) -> None:
        self._live_control_enabled = bool(enabled)

    def send_raw_message(self, message: str) -> bool:
        if self._sender is None or not message:
            return False
        self._sender.send_data(message)
        return True

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def last_manus_recv_unix_s(self) -> float | None:
        return self._last_manus_recv_unix_s

    def initialize(self) -> bool:
        module = self._module
        args = self.args

        try:
            self._max_inflate_seconds_per_finger = module.build_max_seconds_per_finger(
                args.max_inflate_seconds,
                module.DEFAULT_THUMB_MAX_INFLATE_SECONDS,
                args.max_inflate_seconds_per_finger,
            )
            self._max_deflate_seconds_per_finger = module.build_max_seconds_per_finger(
                args.max_deflate_seconds,
                module.DEFAULT_THUMB_MAX_DEFLATE_SECONDS,
                args.max_deflate_seconds_per_finger,
            )
            module.validate_max_seconds_per_finger(self._max_inflate_seconds_per_finger)
            module.validate_max_seconds_per_finger(self._max_deflate_seconds_per_finger)

            self._calibration = module.load_calibration(args.calibration)
            if self._calibration is not None and self._calibration.get("hand") not in (None, args.hand):
                print(f"[WARN] calibration hand={self._calibration.get('hand')} but runtime hand={args.hand}")

            self._reader = module.create_reader(args)
            if not self._reader.initialize():
                self._last_error = "Manus initialize returned False"
                print(f"[ERROR] {self._last_error}")
                return False

            self._sender = module.create_sender(args)
            self._channel_states = {channel.name: module.AirChannelState() for channel in module.AIR_CHANNELS}
            self._initial_angles_out = module.initialize_out_angles(self._calibration)
            self._last_servo_values = module.SERVO_DEFAULTS
            self._last_loop_time = None
            print(
                "[INFO] Manus sync control ready "
                f"(hand={args.hand}, port={args.port}, baudrate={args.baudrate}, calibration={args.calibration})"
            )
            return True
        except Exception as exc:
            self._last_error = str(exc)
            print(f"[ERROR] Manus sync control init failed: {exc}")
            return False

    def reset_open(self, hold_seconds: float = 1.0) -> None:
        """Send a full deflate + servos-to-open signal so the soft hand returns
        to the fully open position, then re-baseline internal state so the next
        tick() restarts cumulative timing from this open pose.

        Meant to be called at the moment a new recording segment starts as a
        "restore" signal before the operator begins teaching.
        """
        module = self._module
        if self._sender is None:
            return

        message = module.deflate_all_message(module.SERVO_DEFAULTS)
        print(f"[INFO] Manus soft-hand reset-open (deflate-all): {message}")

        hold_seconds = max(0.0, float(hold_seconds))
        loop_hz = float(getattr(self.args, "loop_hz", 0.0) or 0.0)
        send_interval = (1.0 / loop_hz) if loop_hz > 0 else 0.05
        deadline = time.time() + hold_seconds
        # Keep the deflate valves open for the whole hold window so the air
        # actually releases; a single message would otherwise be a brief pulse.
        self._sender.send_data(message)
        while time.time() < deadline:
            time.sleep(min(send_interval, max(0.0, deadline - time.time())))
            self._sender.send_data(message)

        self._last_servo_values = module.SERVO_DEFAULTS
        self._channel_states = {channel.name: module.AirChannelState() for channel in module.AIR_CHANNELS}
        self._previous_angles = None
        self._initial_angles_in = None
        self._initial_angles_out = module.initialize_out_angles(self._calibration)
        self._last_loop_time = None

    def tick(self, timestamp_unix_s: float | None = None) -> dict | None:
        hand_frame, manus_recv_unix_s = self._tick_with_recv(timestamp_unix_s=timestamp_unix_s)
        self._last_manus_recv_unix_s = manus_recv_unix_s
        return hand_frame

    def _tick_with_recv(self, timestamp_unix_s: float | None = None) -> tuple[dict | None, float | None]:
        if self._reader is None or self._sender is None or not self._live_control_enabled:
            return None, None

        module = self._module
        args = self.args
        loop_start = float(timestamp_unix_s if timestamp_unix_s is not None else time.time())

        read_result = module.read_hand_data(self._reader)
        hand_data, manus_recv_unix_s = read_result
        if hand_data is None:
            return None, None

        servos = module.servo_values_for_hand(hand_data, self._calibration)
        self._last_servo_values = servos

        if self._previous_angles is None:
            current_angles = module.initialize_previous_angles(hand_data, self._calibration)
            self._previous_angles = current_angles.copy()
            self._initial_angles_in = current_angles.copy()
            actions = {channel.name: "hold" for channel in module.AIR_CHANNELS}
            message = module.hold_message(servos)
            loop_dt = 0.0
        else:
            loop_dt = max(0.0, loop_start - self._last_loop_time) if self._last_loop_time is not None else 0.0
            message, current_angles, actions = module.build_hand_message(
                hand_data,
                self._previous_angles,
                self._initial_angles_in,
                self._initial_angles_out,
                self._channel_states,
                args.deadband_degrees,
                self._max_inflate_seconds_per_finger,
                self._max_deflate_seconds_per_finger,
                loop_dt,
                self._calibration,
                args.extra_deflate_at_open_seconds,
                args.open_angle_threshold_degrees,
            )
            self._previous_angles = current_angles

        self._sender.send_data(message)
        self._last_loop_time = loop_start

        return (
            make_soft_hand_frame(
                timestamp_unix_s=loop_start,
                dt=loop_dt,
                hand_data=hand_data,
                target_angles=current_angles,
                servos=servos,
                message=message,
                actions=actions,
            ),
            manus_recv_unix_s,
        )

    def close(self) -> None:
        module = self._module
        sender = self._sender
        if sender is not None:
            try:
                safe_message = module.deflate_all_message(module.SERVO_DEFAULTS)
                print(f"[INFO] Manus sync control stopping, sending deflate-all: {safe_message}")
                sender.send_data(safe_message)
            except Exception as exc:
                print(f"[WARN] Failed to send deflate-all on Manus sync stop: {exc}")
            finally:
                try:
                    sender.close()
                except Exception:
                    pass
                self._sender = None
        if hasattr(self._reader, "close"):
            self._reader.close()
        self._reader = None
        print("[INFO] Manus sync control stopped.")
