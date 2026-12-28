"""Shared command line for the two recording modes."""

import argparse
import math
from pathlib import Path

from .config import (
    BUTTONS,
    DEFAULT_BAUDRATE,
    ROOT,
    add_task_argument,
    hand_profile,
    read_task,
    resolve_prompts,
    tasks,
)
from .video import resolve_video_source


def parser(vr):
    p = argparse.ArgumentParser(description="SoftSkill " + ("VR" if vr else "Manus") + " recording")
    add_task_argument(p, required=False)
    p.add_argument(
        "--task-name", help="Output directory name. openbookvr selects page_turning if --task is omitted."
    )
    p.add_argument("--mode", choices=["collect"], default="collect", help=argparse.SUPPRESS)
    p.add_argument("--output-root", type=Path, default=ROOT / "records")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--prompt", action="append", help="Repeat in stage order. Replaces task prompts.")
    group.add_argument("--prompts", help="Pipe-separated stages")
    group.add_argument("--prompts-file", type=Path, help="UTF-8 file with one stage per line")
    p.add_argument("--collect-seconds", type=float, default=30 if vr else 60)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--max-hold-frames", type=int, default=10)
    p.add_argument(
        "--source",
        default="auto",
        help="USB camera index or path, auto (default), or none for RealSense only",
    )
    p.add_argument("--exposure", type=float, default=100)
    p.add_argument("--brightness", type=float, default=64)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--realsense", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--realsense-serial", default="")
    p.add_argument("--realsense-width", type=int, default=640)
    p.add_argument("--realsense-height", type=int, default=480)
    p.add_argument("--no-realsense-raw", action="store_true", help="Skip Z16 PNG files")
    p.add_argument("--no-preview", action="store_true")
    mapping = p.add_mutually_exclusive_group()
    mapping.add_argument(
        "--calib-config", type=Path, help="Use a fixed VR-to-arm JSON instead of dock alignment"
    )
    mapping.add_argument("--raw-only", action="store_true", help="Skip dock alignment, mapped poses and IK")
    p.add_argument("--reset-arm", action="store_true", help="Enable Piper and command home at startup")
    p.add_argument(
        "--no-arm-reset", action="store_false", dest="reset_arm", default=False, help=argparse.SUPPRESS
    )
    p.add_argument("--vr-dry-run", action="store_true", help="VR and camera only. No hand or arm reset.")
    if vr:
        p.add_argument("--gesture-config", type=Path, help="Explicit task-specific gesture JSON")
        p.add_argument(
            "--soft-hand-dry-run", action="store_true", help="Track VR gestures without serial writes"
        )
        p.add_argument("--soft-hand-port", dest="port", default="/dev/ttyUSB0")
        p.add_argument("--soft-hand-baudrate", dest="baudrate", type=int, default=DEFAULT_BAUDRATE)
        p.add_argument("--soft-hand-reset-open-seconds", type=float, dest="reset", default=1.0)
    else:
        p.add_argument("--manus-port", dest="port", default="/dev/ttyUSB0")
        p.add_argument(
            "--manus-baudrate", dest="baudrate", type=int, default=DEFAULT_BAUDRATE,
            help="Soft-hand serial baud rate (default: %(default)s)",
        )
        p.add_argument("--manus-hand", choices=["left", "right"], default="right")
        p.add_argument("--manus-dry-run", action="store_true")
        p.add_argument(
            "--manus-simulate", action="store_true", help="Simulate glove data with serial writes disabled"
        )
        p.add_argument("--manus-reset-open-seconds", type=float, dest="reset", default=1.0)
        p.add_argument("--manus-max-inflate-seconds-per-finger")
        p.add_argument("--manus-max-deflate-seconds-per-finger")
    return p


def prepare(a, vr):
    key = a.task or a.task_name
    if not a.task and key == "openbookvr" and key not in tasks():
        key = "page_turning"
    if not key:
        raise ValueError("Use --task or --task-name")
    task = read_task(key) if a.task or key in tasks() else {"name": key, "stages": [], "gesture_profile": None}
    name = a.task_name or key
    if not all(ch.isalnum() or ch in "_-" for ch in name):
        raise ValueError("Use letters, digits, underscores and hyphens for --task-name")
    prompts = resolve_prompts(a, task)
    if (
        not all(
            math.isfinite(n) and n > 0
            for n in [
                a.collect_seconds,
                a.fps,
                a.width,
                a.height,
                a.realsense_width,
                a.realsense_height,
                a.baudrate,
            ]
        )
        or a.reset < 0
        or not math.isfinite(a.reset)
        or a.max_hold_frames < 0
    ):
        raise ValueError("Check duration, FPS, dimensions, baud rate and hold settings")
    if a.vr_dry_run and a.reset_arm:
        raise ValueError("Arm reset is incompatible with --vr-dry-run")
    if a.calib_config:
        from .mapping import load_calibration

        load_calibration(a.calib_config)
    print(f"{task['name']} | {'VR' if vr else 'Manus'} | {a.collect_seconds:g}s at {a.fps} Hz")
    print(
        "[Recording] Left controller for both VR and Manus\n"
        "  X  Start recording, or keep the completed episode and start the next one.\n"
        "  Y  Discard the completed episode and record it again.\n"
        "  LT (trigger)  Advance to the next stage, or end the episode in the final stage.\n"
        "  LG (grip)     Smooth poses, solve offline IK and smooth joints after recording.\n"
        "                Unavailable in raw-only mode.",
        flush=True,
    )
    if vr:
        print(
            "[Hand] Use RT, RG or A on the right controller to select a configured gesture. "
            "Press the active button again to reset the hand.",
            flush=True,
        )
    annotations = {stage["prompt"]: stage["observed_gestures"] for stage in task["stages"]}
    for i, prompt in enumerate(prompts, 1):
        keys = ", ".join(f"{g}={BUTTONS[g]}" for g in annotations.get(prompt, []) if g)
        print(f"{i}. {prompt}" + (f"  [observed right-hand buttons: {keys}]" if vr and keys else ""))
    if a.raw_only:
        print("[Pose] Raw-only mode skips alignment and IK.")
    elif a.calib_config:
        print(f"[Pose] Skipping dock alignment. Using calibration from {a.calib_config}")
    else:
        print("[Pose] Place the right-hand collector in its dock and wait for automatic alignment.", flush=True)
    print("Output:", a.output_root / name)
    a.control_config = {
        "task": key,
        "port": a.port,
        "baudrate": a.baudrate,
        "serial_enabled": not a.vr_dry_run
        and not (a.soft_hand_dry_run if vr else a.manus_simulate or a.manus_dry_run),
        "reset_open_seconds": a.reset,
        "reset_arm": a.reset_arm,
    }
    if not vr:
        a.control_config.update(
            hand=a.manus_hand,
            simulate=a.manus_simulate,
            max_inflate_seconds_per_finger=a.manus_max_inflate_seconds_per_finger,
            max_deflate_seconds_per_finger=a.manus_max_deflate_seconds_per_finger,
        )
    sequences = None
    if vr:
        selected = hand_profile(key, task, a.gesture_config)
        if selected:
            profile, source, sequences = selected
            if not a.vr_dry_run:
                a.control_config.update(
                    profile=profile.name,
                    source=source,
                    buttons=BUTTONS,
                    sequences={
                        code: [{"message": msg, "seconds": delay} for msg, delay in steps]
                        for code, steps in sequences.items()
                    },
                )
        elif not a.vr_dry_run:
            raise ValueError(
                f"{key}: VR sequence pending. Supply --gesture-config or use --vr-dry-run for pose/video only."
            )
    return name, prompts, sequences


def controller(a, vr, sequences):
    if a.vr_dry_run:
        return None
    if vr:
        from hardware.vr_hand import VRSoftHandSyncController, build_vr_soft_hand_args

        return VRSoftHandSyncController(
            build_vr_soft_hand_args(port=a.port, baudrate=a.baudrate, dry_run=a.soft_hand_dry_run),
            gesture_sequences=sequences,
        )
    from hardware.manus import ManusSoftHandSyncController, build_manus_args

    return ManusSoftHandSyncController(
        build_manus_args(
            port=a.port,
            baudrate=a.baudrate,
            hand=a.manus_hand,
            loop_hz=a.fps,
            max_inflate_seconds_per_finger=a.manus_max_inflate_seconds_per_finger,
            max_deflate_seconds_per_finger=a.manus_max_deflate_seconds_per_finger,
            dry_run=a.manus_dry_run or a.manus_simulate,
            simulate=a.manus_simulate,
        )
    )


def main(vr, argv=None):
    p = parser(vr)
    a = p.parse_args(argv)

    try:
        name, prompts, seq = prepare(a, vr)
        source = resolve_video_source(a.source, realsense_enabled=a.realsense)
    except (KeyError, ValueError, OSError, TypeError) as e:
        p.error(str(e))
    import cv2  # noqa: F401
    import rclpy  # noqa: F401
    from piper_ros_control.nodes.piper_controller import PiperController  # noqa: F401

    from .recorder import Recorder

    if a.realsense:
        from .realsense_capture import RealsenseCapture  # noqa: F401
    print("Camera:", source, "RealSense:", a.realsense, "Hand port:", a.port, a.baudrate)
    hand = controller(a, vr, seq)
    recorder = Recorder(
        source=source,
        output_dir=a.output_root,
        fallback_fps=a.fps,
        width=a.width,
        height=a.height,
        brightness=a.brightness,
        exposure=a.exposure,
        auto_save_seconds=a.collect_seconds,
        hand_controller=hand,
        control_config=a.control_config,
        vr_hand=vr,
        vr_dry_run=a.vr_dry_run,
        arm_reset_home=a.reset_arm,
        reset_open_seconds=a.reset,
        calib_config_path=a.calib_config,
        raw_only=a.raw_only,
        prompts=prompts,
        max_hold_frames=a.max_hold_frames,
        realsense_enabled=a.realsense,
        realsense_only=source == "none",
        realsense_serial=a.realsense_serial,
        realsense_width=a.realsense_width,
        realsense_height=a.realsense_height,
        realsense_save_raw=not a.no_realsense_raw,
    )
    try:
        if hand and not hand.initialize():
            raise SystemExit(hand.last_error)
        recorder.run(name, preview=not a.no_preview)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        if hand:
            hand.close()
