"""Map twenty glove joint readings to air channels and two servo positions."""

import json
import math
import sys
import time
from dataclasses import dataclass

from .serial_io import DryRunSender, SerialSender

DEFAULT_DEADBAND_DEGREES = 2
DEFAULT_MAX_INFLATE_SECONDS = 1.5
DEFAULT_MAX_DEFLATE_SECONDS = 1.5
DEFAULT_THUMB_MAX_INFLATE_SECONDS = 4.0
DEFAULT_THUMB_MAX_DEFLATE_SECONDS = 1.5
DEFAULT_EXTRA_DEFLATE_AT_OPEN_SECONDS = 0.35
DEFAULT_OPEN_ANGLE_THRESHOLD_DEGREES = 5.0
DEFAULT_LOOP_HZ = 60.0
DEFAULT_PORT = "/dev/ttyUSB0" if sys.platform != "win32" else "COM3"
DEFAULT_BAUDRATE = 115200

MESSAGE_FIELD_COUNT = 20

# Servo endpoints for thumb MCP and spread
MOTOR1_OUTPUT_OPEN = 100
MOTOR1_OUTPUT_FIST = 30
MOTOR2_OUTPUT_OPEN = 40
MOTOR2_OUTPUT_FIST = 120
# Invert only the tracking direction, preserving reset positions.
MOTOR1_INVERT = False
MOTOR2_INVERT = True

SERVO_DEFAULTS = (MOTOR1_OUTPUT_OPEN, MOTOR2_OUTPUT_OPEN)

# Default thumb input ranges.
THUMB_MCP_INPUT_OPEN_DEGREES = 46
THUMB_MCP_INPUT_FIST_DEGREES = 8
THUMB_SPREAD_INPUT_OPEN_DEGREES = 5
THUMB_SPREAD_INPUT_FIST_DEGREES = 41

AIR_TARGET_MAX_DEGREES = 90.0
THUMB_PIP_INPUT_MAX_DEGREES = 40.0
THUMB_DIP_INPUT_MAX_DEGREES = 55.0
PIP_INPUT_MAX_DEGREES = 110.0
DIP_INPUT_MAX_DEGREES = 70.0
MCP_INPUT_MAX_DEGREES = 70.0

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")

FINGER_BASE_INDEX = {
    "Thumb": 0,
    "Index": 4,
    "Middle": 8,
    "Ring": 12,
    "Pinky": 16,
}

JOINT_OFFSET = {
    "Spread": 0,
    "MCP": 1,
    "PIP": 2,
    "DIP": 3,
}


@dataclass
class AirChannel:
    name: str
    finger: str
    kind: str
    out_index: int
    pump_index: int


@dataclass
class AirChannelState:
    t_glove_in: float = 0.0
    t_hand_in: float = 0.0
    t_glove_out: float = 0.0
    t_hand_out: float = 0.0
    last_action: str = "hold"
    motion_direction: str = "hold"


AIR_CHANNELS = [
    AirChannel("Thumbx_PIP_DIP", "Thumb", "PIP_DIP", 0, 3),
    AirChannel("Index_PIP_DIP", "Index", "PIP_DIP", 1, 4),
    AirChannel("Index_MCP", "Index", "MCP", 2, 5),
    AirChannel("Middle_PIP_DIP", "Middle", "PIP_DIP", 6, 9),
    AirChannel("Middle_MCP", "Middle", "MCP", 7, 10),
    AirChannel("Ring_PIP_DIP", "Ring", "PIP_DIP", 8, 11),
    AirChannel("Ring_MCP", "Ring", "MCP", 12, 15),
    AirChannel("Pinky_PIP_DIP", "Pinky", "PIP_DIP", 13, 16),
    AirChannel("Pinky_MCP", "Pinky", "MCP", 14, 17),
]


def clamp(value, min_value, max_value):
    return max(min_value, min(max_value, float(value)))


def build_max_seconds_per_finger(other_finger_default, thumb_default, per_finger_arg=None):
    result = {
        finger: float(thumb_default if finger == "Thumb" else other_finger_default) for finger in FINGERS
    }
    if per_finger_arg is None:
        return result

    parts = [part.strip() for part in str(per_finger_arg).split(",")]
    if len(parts) != len(FINGERS):
        raise ValueError(
            f"expected {len(FINGERS)} comma-separated values for {','.join(FINGERS)}, got {len(parts)}"
        )

    for finger, part in zip(FINGERS, parts):
        value = float(part)
        if value <= 0:
            raise ValueError(f"{finger} seconds must be greater than 0, got {value}")
        result[finger] = value
    return result


def validate_max_seconds_per_finger(per_finger_seconds):
    for finger in FINGERS:
        value = per_finger_seconds.get(finger)
        if value is None:
            raise ValueError(f"missing seconds for finger {finger}")
        if value <= 0:
            raise ValueError(f"{finger} seconds must be greater than 0, got {value}")


def format_max_seconds_per_finger(per_finger_seconds):
    return ", ".join(f"{finger}={per_finger_seconds[finger]:g}s" for finger in FINGERS)


def joint_value(hand_data, finger, joint):
    return float(hand_data[FINGER_BASE_INDEX[finger] + JOINT_OFFSET[joint]])


def pip_dip_input_max_degrees(finger):
    if finger == "Thumb":
        return THUMB_PIP_INPUT_MAX_DEGREES, THUMB_DIP_INPUT_MAX_DEGREES
    return PIP_INPUT_MAX_DEGREES, DIP_INPUT_MAX_DEGREES


def clamped_pip_dip_input(hand_data, finger):
    pip_max, dip_max = pip_dip_input_max_degrees(finger)
    pip = clamp(joint_value(hand_data, finger, "PIP"), 0.0, pip_max)
    dip = clamp(joint_value(hand_data, finger, "DIP"), 0.0, dip_max)
    return pip, dip


def interpolate_clamped(value, in_min, in_max, out_min, out_max):
    low = min(in_min, in_max)
    high = max(in_min, in_max)
    value = clamp(value, low, high)
    ratio = (value - in_min) / (in_max - in_min)
    return out_min + ratio * (out_max - out_min)


def safe_interpolate_clamped(value, in_min, in_max, out_min, out_max):
    if abs(float(in_max) - float(in_min)) < 1e-6:
        return (float(out_min) + float(out_max)) / 2.0
    return interpolate_clamped(value, in_min, in_max, out_min, out_max)


def load_calibration(calibration_path):
    if calibration_path is None:
        return None
    with open(calibration_path, "r", encoding="utf-8") as file:
        calibration = json.load(file)
    if "air_channels" not in calibration:
        raise ValueError("Calibration file is missing 'air_channels'")
    return calibration


def channel_input_value(hand_data, channel):
    if channel.kind == "PIP_DIP":
        dip = joint_value(hand_data, channel.finger, "DIP")
        pip = joint_value(hand_data, channel.finger, "PIP")
        return (dip + pip) / 2.0
    if channel.kind == "MCP":
        return joint_value(hand_data, channel.finger, "MCP")
    raise ValueError(f"Unsupported air channel kind: {channel.kind}")


def channel_calibration_entry(calibration, channel_name):
    if calibration is None:
        return None
    return calibration.get("air_channels", {}).get(channel_name)


def channel_target_angle_range(channel, calibration=None):
    entry = channel_calibration_entry(calibration, channel.name)
    if entry is not None:
        target_open = float(entry.get("target_open", 0.0))
        target_fist = float(entry.get("target_fist", AIR_TARGET_MAX_DEGREES))
        target_range = abs(target_fist - target_open)
        if target_range > 1e-6:
            return target_range

    if channel.kind == "PIP_DIP":
        pip_max, dip_max = pip_dip_input_max_degrees(channel.finger)
        return (pip_max + dip_max) / 2.0
    if channel.kind == "MCP":
        return AIR_TARGET_MAX_DEGREES
    raise ValueError(f"Unsupported air channel kind: {channel.kind}")


def channel_deadband_degrees(calibration, channel_name, default_deadband_degrees):
    entry = channel_calibration_entry(calibration, channel_name)
    if entry is None:
        return default_deadband_degrees
    return float(entry.get("deadband_degrees", default_deadband_degrees))


def target_angle_for_channel(hand_data, channel, calibration=None):
    entry = channel_calibration_entry(calibration, channel.name)
    if entry is not None:
        return safe_interpolate_clamped(
            channel_input_value(hand_data, channel),
            float(entry["input_open"]),
            float(entry["input_fist"]),
            float(entry.get("target_open", 0.0)),
            float(entry.get("target_fist", AIR_TARGET_MAX_DEGREES)),
        )

    if channel.kind == "PIP_DIP":
        pip, dip = clamped_pip_dip_input(hand_data, channel.finger)
        return (pip + dip) / 2.0
    if channel.kind == "MCP":
        return safe_interpolate_clamped(
            joint_value(hand_data, channel.finger, "MCP"),
            0.0,
            MCP_INPUT_MAX_DEGREES,
            0.0,
            AIR_TARGET_MAX_DEGREES,
        )
    raise ValueError(f"Unsupported air channel kind: {channel.kind}")


def servo_input_value(hand_data, servo_entry, default_joint):
    finger = servo_entry.get("input_finger", "Thumb")
    joint = servo_entry.get("input_joint", default_joint)
    return joint_value(hand_data, finger, joint)


def mapped_servo_value(
    hand_data,
    servo_entry,
    default_joint,
    default_output_open,
    default_output_fist,
    force_invert=False,
):
    output_open = float(servo_entry.get("output_open", default_output_open))
    output_fist = float(servo_entry.get("output_fist", default_output_fist))
    if bool(servo_entry.get("invert", False)) ^ bool(force_invert):
        output_open, output_fist = output_fist, output_open
    return safe_interpolate_clamped(
        servo_input_value(hand_data, servo_entry, default_joint),
        float(servo_entry["input_open"]),
        float(servo_entry["input_fist"]),
        output_open,
        output_fist,
    )


def servo_values_for_hand(hand_data, calibration=None):
    servos = {} if calibration is None else calibration.get("servos", {})
    thumb_spread = joint_value(hand_data, "Thumb", "Spread")
    thumb_mcp = joint_value(hand_data, "Thumb", "MCP")

    # motor1 = Thumb MCP (open to flex)
    motor1_output_open, motor1_output_fist = MOTOR1_OUTPUT_OPEN, MOTOR1_OUTPUT_FIST
    if MOTOR1_INVERT:
        motor1_output_open, motor1_output_fist = motor1_output_fist, motor1_output_open
    motor1_calibration = servos.get("thumb_mcp_motor1") or servos.get("thumb_spread_motor1")
    if motor1_calibration is None:
        motor1 = safe_interpolate_clamped(
            thumb_mcp,
            THUMB_MCP_INPUT_OPEN_DEGREES,
            THUMB_MCP_INPUT_FIST_DEGREES,
            motor1_output_open,
            motor1_output_fist,
        )
    else:
        default_joint = motor1_calibration.get("input_joint", "MCP")
        motor1 = mapped_servo_value(
            hand_data,
            motor1_calibration,
            default_joint,
            MOTOR1_OUTPUT_OPEN,
            MOTOR1_OUTPUT_FIST,
            force_invert=MOTOR1_INVERT,
        )

    # motor2 = Thumb Spread (open to opposition)
    motor2_output_open, motor2_output_fist = MOTOR2_OUTPUT_OPEN, MOTOR2_OUTPUT_FIST
    if MOTOR2_INVERT:
        motor2_output_open, motor2_output_fist = motor2_output_fist, motor2_output_open
    motor2_calibration = servos.get("thumb_spread_motor2") or servos.get("thumb_mcp_motor2")
    if motor2_calibration is None:
        motor2 = safe_interpolate_clamped(
            thumb_spread,
            THUMB_SPREAD_INPUT_OPEN_DEGREES,
            THUMB_SPREAD_INPUT_FIST_DEGREES,
            motor2_output_open,
            motor2_output_fist,
        )
    else:
        default_joint = motor2_calibration.get("input_joint", "Spread")
        motor2 = mapped_servo_value(
            hand_data,
            motor2_calibration,
            default_joint,
            MOTOR2_OUTPUT_OPEN,
            MOTOR2_OUTPUT_FIST,
            force_invert=MOTOR2_INVERT,
        )

    return int(round(clamp(motor1, 0, 180))), int(round(clamp(motor2, 0, 180)))


def update_air_channel_state(
    current_angle,
    previous_angle,
    initial_angle_in,
    initial_angle_out,
    state,
    deadband_degrees,
    max_inflate_seconds,
    max_deflate_seconds,
    loop_dt,
    target_angle_range,
    extra_deflate_at_open_seconds,
    open_angle_threshold_degrees,
):
    delta_angle = current_angle - previous_angle
    angle_range = max(float(target_angle_range), 1e-6)
    cumulative_in_angle = clamp(current_angle - initial_angle_in, 0.0, angle_range)
    cumulative_out_angle = clamp(initial_angle_out - current_angle, 0.0, angle_range)

    state.t_glove_in = cumulative_in_angle / angle_range * max_inflate_seconds
    state.t_glove_out = cumulative_out_angle / angle_range * max_deflate_seconds

    if delta_angle > deadband_degrees:
        if state.motion_direction != "inflate":
            state.t_hand_in = 0.0
        state.motion_direction = "inflate"
    elif delta_angle < -deadband_degrees:
        if state.motion_direction != "deflate":
            state.t_hand_out = 0.0
        state.motion_direction = "deflate"

    deflate_target_seconds = state.t_glove_out
    if state.motion_direction == "deflate" and current_angle <= open_angle_threshold_degrees:
        deflate_target_seconds += extra_deflate_at_open_seconds

    action = "hold"
    out_value = 0
    pump_value = 0
    if state.motion_direction == "inflate" and state.t_hand_in < state.t_glove_in:
        state.t_hand_in += loop_dt
        action = "inflate"
        pump_value = 1

    elif state.motion_direction == "deflate" and state.t_hand_out < deflate_target_seconds:
        state.t_hand_out += loop_dt
        action = "deflate"
        out_value = 1

    state.last_action = action

    return out_value, pump_value, action


def build_hand_message(
    hand_data,
    previous_angles,
    initial_angles_in,
    initial_angles_out,
    channel_states,
    default_deadband_degrees,
    max_inflate_seconds_per_finger,
    max_deflate_seconds_per_finger,
    loop_dt,
    calibration=None,
    extra_deflate_at_open_seconds=DEFAULT_EXTRA_DEFLATE_AT_OPEN_SECONDS,
    open_angle_threshold_degrees=DEFAULT_OPEN_ANGLE_THRESHOLD_DEGREES,
):
    fields = [0] * MESSAGE_FIELD_COUNT
    current_angles = {}
    actions = {}

    for channel in AIR_CHANNELS:
        current_angle = target_angle_for_channel(hand_data, channel, calibration)
        previous_angle = previous_angles[channel.name]
        state = channel_states[channel.name]
        deadband_degrees = channel_deadband_degrees(
            calibration,
            channel.name,
            default_deadband_degrees,
        )
        target_angle_range = channel_target_angle_range(channel, calibration)
        out_value, pump_value, action = update_air_channel_state(
            current_angle,
            previous_angle,
            initial_angles_in[channel.name],
            initial_angles_out[channel.name],
            state,
            deadband_degrees,
            max_inflate_seconds_per_finger[channel.finger],
            max_deflate_seconds_per_finger[channel.finger],
            loop_dt,
            target_angle_range,
            extra_deflate_at_open_seconds,
            open_angle_threshold_degrees,
        )

        fields[channel.out_index] = out_value
        fields[channel.pump_index] = pump_value
        current_angles[channel.name] = current_angle
        actions[channel.name] = action

    fields[18], fields[19] = servo_values_for_hand(hand_data, calibration)
    message = ";".join(str(value) for value in fields)
    return message, current_angles, actions


def hold_message(servo_values=SERVO_DEFAULTS):
    fields = [0] * MESSAGE_FIELD_COUNT
    fields[18], fields[19] = servo_values
    return ";".join(str(value) for value in fields)


def deflate_all_message(servo_values=SERVO_DEFAULTS):
    fields = [0] * MESSAGE_FIELD_COUNT
    for channel in AIR_CHANNELS:
        fields[channel.out_index] = 1
        fields[channel.pump_index] = 0
    fields[18], fields[19] = servo_values
    return ";".join(str(value) for value in fields)


def read_hand_data(reader):
    """Normalize reader.read() to (hand_data, recv_unix_s)."""
    result = reader.read()
    if result is None:
        return None, None
    if isinstance(result, tuple):
        hand_data, recv_unix_s = result
        return hand_data, recv_unix_s
    return result, None


class ManusHandReader:
    def __init__(self, hand):
        self.hand = hand
        self.collector = None

    def initialize(self):
        from .bridge import ManusDataCollector

        self.collector = ManusDataCollector()
        return self.collector.initialize()

    def read(self):
        left, right, timestamp = self.collector.read_data()
        return (left if self.hand == "left" else right), timestamp

    def close(self):
        if self.collector:
            self.collector.close()


class SimulatedHandReader:
    def __init__(self):
        self.start_time = time.time()

    def initialize(self):
        print("Using simulated Manus samples")
        return True

    def read(self):
        elapsed = time.time() - self.start_time
        now = time.time()
        data = [0.0] * 20
        for finger, base_index in FINGER_BASE_INDEX.items():
            phase = list(FINGER_BASE_INDEX).index(finger) * 0.35
            bend = (math.sin(elapsed * 0.9 + phase) + 1.0) / 2.0
            pip_max, dip_max = pip_dip_input_max_degrees(finger)
            data[base_index + JOINT_OFFSET["Spread"]] = 25.0 * bend
            data[base_index + JOINT_OFFSET["MCP"]] = MCP_INPUT_MAX_DEGREES * bend
            data[base_index + JOINT_OFFSET["PIP"]] = pip_max * bend
            data[base_index + JOINT_OFFSET["DIP"]] = dip_max * bend
        return data, now


def create_reader(args):
    if args.simulate:
        return SimulatedHandReader()
    return ManusHandReader(args.hand)


def create_sender(args):
    if args.dry_run:
        return DryRunSender()
    return SerialSender(args.port, args.baudrate)


def initialize_previous_angles(hand_data, calibration=None):
    return {
        channel.name: target_angle_for_channel(hand_data, channel, calibration) for channel in AIR_CHANNELS
    }


def initialize_out_angles(calibration=None):
    return {channel.name: channel_target_angle_range(channel, calibration) for channel in AIR_CHANNELS}
