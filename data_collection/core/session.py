"""Frame capture, time alignment, controller feedback and per-episode storage."""

from __future__ import annotations

import csv
import json
import math
import shutil
import threading
import time
from pathlib import Path

from hardware.vr_hand import gesture_code_from_hand_frame

from hardware.manus import air_channel_names

from . import feedback
from .mapping import load_calibration, vr_pose_to_arm_pose
from .source_timestamps import SOURCE_TIMESTAMP_CSV_FIELDS, SampleSourceTimestamps
from .video import TASK_METADATA_FILENAME, VideoRecorder

DEFAULT_MAX_HOLD_FRAMES = 10
AIR_CHANNEL_NAMES = air_channel_names()
SOFT_HAND_CSV_FIELDS = (
    ["soft_hand_message"]
    + [f"manus_{i}" for i in range(20)]
    + [f"target_angle_{name}" for name in AIR_CHANNEL_NAMES]
)


def empty_soft_hand_csv_fields() -> dict[str, str]:
    row = {"soft_hand_message": ""}
    row.update({f"manus_{index}": "" for index in range(20)})
    row.update({f"target_angle_{name}": "" for name in AIR_CHANNEL_NAMES})
    return row


def soft_hand_frame_to_csv_fields(hand_frame: dict | None) -> dict[str, str]:
    if hand_frame is None:
        return empty_soft_hand_csv_fields()

    row = empty_soft_hand_csv_fields()
    row["soft_hand_message"] = hand_frame["message"]

    for index, value in enumerate(hand_frame["manus"]):
        row[f"manus_{index}"] = f"{float(value):.6f}"

    for name in AIR_CHANNEL_NAMES:
        row[f"target_angle_{name}"] = f"{hand_frame['target_angles'][name]:.6f}"

    return row


ARM_POSE_CSV_FIELDS = [
    "arm_x",
    "arm_y",
    "arm_z",
    "arm_roll_deg",
    "arm_pitch_deg",
    "arm_yaw_deg",
]
# Predicted arm TCP pose mapped from the VR controller via the calibration result.
PREDICTED_POSE_CSV_FIELDS = [
    "x",
    "y",
    "z",
    "roll_deg",
    "pitch_deg",
    "yaw_deg",
]
# Thumb default input-angle constants (used when no Manus calibration file is loaded)
# recorded into task_metadata.yaml for reproducibility.
THUMB_DEFAULT_INPUT_PARAM_KEYS = [
    "THUMB_MCP_INPUT_OPEN_DEGREES",
    "THUMB_MCP_INPUT_FIST_DEGREES",
    "THUMB_SPREAD_INPUT_OPEN_DEGREES",
    "THUMB_SPREAD_INPUT_FIST_DEGREES",
]
RAW_VR_FIELD_NAMES = [
    "raw_x",
    "raw_y",
    "raw_z",
    "raw_roll_deg",
    "raw_pitch_deg",
    "raw_yaw_deg",
]
RAW_VR_CSV_FIELDS = (
    [
        "timestamp_unix_s",
        "prompt_text",
        "vr_held",
        "manus_held",
        "vr_right_raw",
    ]
    + RAW_VR_FIELD_NAMES
    + SOURCE_TIMESTAMP_CSV_FIELDS
    + ARM_POSE_CSV_FIELDS
    + [*SOFT_HAND_CSV_FIELDS]
)

SOURCE_VIDEO_TIMESTAMP_FIELDS = [
    "frame_index",
    "timestamp_unix_s",
] + SOURCE_TIMESTAMP_CSV_FIELDS


def primary_sample_timestamp_unix_s(source_ts: SampleSourceTimestamps) -> float:
    for attr_name in ("usb_video_host_unix_s", "realsense_rgb_host_unix_s"):
        value = getattr(source_ts, attr_name)
        if value is not None:
            return float(value)
    return time.time()


def empty_arm_pose_fields() -> dict[str, str]:
    return {field: "" for field in ARM_POSE_CSV_FIELDS}


def parse_raw_vr_pose(raw_text: str | None) -> list[float] | None:
    if raw_text is None or raw_text.isspace():
        return None
    try:
        values = [float(value) for value in raw_text.split()]
    except ValueError:
        return None
    if len(values) != 6 or not all(math.isfinite(x) for x in values):
        return None
    return values


VR_FIELDS = RAW_VR_CSV_FIELDS[: -len(SOFT_HAND_CSV_FIELDS)] + ["soft_hand_message", "gesture"]


class Session(VideoRecorder):
    def __init__(
        self,
        *args,
        hand_controller=None,
        control_config=None,
        reset_open_seconds=1.0,
        arm_reset_home=False,
        arm_move_speed=30,
        arm_home_wait_seconds=2.0,
        vr_hand=False,
        calib_config_path=None,
        raw_only=False,
        vr_dry_run: bool = False,
        prompts: list[str] | None = None,
        realsense_enabled: bool = False,
        realsense_serial: str = "",
        realsense_width: int = 640,
        realsense_height: int = 480,
        realsense_save_raw: bool = True,
        realsense_only: bool = False,
        max_hold_frames: int = DEFAULT_MAX_HOLD_FRAMES,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.vr_hand = vr_hand
        self.arm_reset_home = arm_reset_home
        self.arm_move_speed = arm_move_speed
        self.arm_home_wait_seconds = arm_home_wait_seconds
        self.hand_controller = hand_controller
        self.control_config = control_config or {}
        self.reset_open_seconds = reset_open_seconds
        self._skipped_incomplete_frames = 0
        self._left_workflow_tracker = None
        self.auto_align = not raw_only and calib_config_path is None
        self._vr_calib = load_calibration(calib_config_path) if calib_config_path else None
        self.vr_dry_run = vr_dry_run
        self.max_hold_frames = max(0, int(max_hold_frames))
        self.prompts = list(prompts or [])
        self.realsense_enabled = realsense_enabled or realsense_only
        self.realsense_only = realsense_only
        self.realsense_serial = realsense_serial.strip()
        self.realsense_width = int(realsense_width)
        self.realsense_height = int(realsense_height)
        self.realsense_save_raw = realsense_save_raw
        self._realsense = None
        self._realsense_rgb_writer = None
        self._realsense_depth_z16_dir: Path | None = None
        self._skip_missing_raw = 0
        self._skip_invalid_raw = 0
        self._skip_missing_hand = 0
        self._next_skip_report_time = 0.0
        self._last_raw_text: str | None = None
        self._arm_pose_node = None
        self._ros_executor = None
        self._collection_started = False
        self._ctx_task_name: str | None = None
        self._ctx_frame_width = 0
        self._ctx_frame_height = 0
        self._ctx_fps = 0.0
        self._vr_buttons_armed = False
        self._vr_buttons_arm_deadline = 0.0
        self._discard_count = 0
        self._awaiting_decision = False
        self._pending_saved_index: int | None = None
        self._pending_saved_paths: dict[str, Path] | None = None
        self._current_prompt_index = 0
        self._trigger_count = 0
        self._reset_hold_state()

    def _reset_arm_to_home(self) -> None:
        """Enable the Piper arm and move all joints to the zero (home) position.

        Runs once at program startup as a restore signal. A short-lived
        PiperController node is created, spun, commanded home, then torn down so
        it does not interfere with the VR->IK teleoperation during recording.
        """
        import rclpy
        from rclpy.executors import SingleThreadedExecutor

        created_init = False
        if not rclpy.ok():
            rclpy.init()
            created_init = True

        from piper_ros_control.nodes.piper_controller import PiperController

        arm = PiperController(
            node_name="vr_recorder_arm_reset",
            allow_reset=True,
        )
        executor = SingleThreadedExecutor()
        executor.add_node(arm)
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()
        try:
            time.sleep(1.0)
            print("[INIT] Resetting arm: enabling and moving all joints to 0 (home)...", flush=True)
            arm.reset_home(self.arm_move_speed)
            time.sleep(max(0.0, self.arm_home_wait_seconds))
            print("[INIT] Arm home command sent.", flush=True)
        finally:
            executor.shutdown()
            arm.destroy_node()
            spin_thread.join(timeout=2.0)
            if created_init:
                rclpy.shutdown()

    def _counts(self):
        node = self._left_workflow_tracker
        return (
            node.get_x_save_press_count(),
            node.get_y_discard_press_count(),
            node.get_side_press_count(),
            node.get_front_press_count(),
        )

    def _sync_vr_button_baselines(self):
        (self._save_count, self._discard_count, self._side_count, self._trigger_count) = self._counts()

    def _reset_prompt_state(self) -> None:
        self._current_prompt_index = 0

    def _current_prompt_text(self) -> str:
        if not self.prompts:
            return ""
        index = min(max(self._current_prompt_index, 0), len(self.prompts) - 1)
        return self.prompts[index]

    def _print_prompt_controls(self) -> None:
        if self._current_prompt_index + 1 < len(self.prompts):
            print("[Recording] Press LT on the left controller to advance to the next stage.", flush=True)
        else:
            print("[Recording] Final stage. Press LT on the left controller to end this episode.", flush=True)

    def _handle_prompt_trigger_presses(self, press_count: int) -> None:
        if not self._ensure_vr_buttons_armed():
            return
        if not self._recording_active or self._awaiting_decision or not self.prompts:
            return
        while self._trigger_count < press_count:
            self._trigger_count += 1
            if self._current_prompt_index < len(self.prompts) - 1:
                self._current_prompt_index += 1
                feedback.beep()
                text = self.prompts[self._current_prompt_index]
                print(
                    f"[INFO] Prompt switched to {self._current_prompt_index + 1}/{len(self.prompts)}: {text}",
                    flush=True,
                )
                self._print_prompt_controls()
            else:
                print(
                    f"[INFO] Last prompt reached ({len(self.prompts)}/{len(self.prompts)}); "
                    f"ending segment early: {self.prompts[-1]}",
                    flush=True,
                )
                self._complete_segment_and_wait()
                break

    def _remember_recording_context(
        self,
        task_name: str,
        frame_width: int,
        frame_height: int,
        fps: float,
    ) -> None:
        self._ctx_task_name = task_name
        self._ctx_frame_width = frame_width
        self._ctx_frame_height = frame_height
        self._ctx_fps = fps

    def _open_next_segment(self) -> None:
        if not self._collection_started or self._ctx_task_name is None:
            return
        self._open_segment(
            self._ctx_task_name,
            self._segment_index,
            self._ctx_frame_width,
            self._ctx_frame_height,
            self._ctx_fps,
        )

    def _delete_segment_files(self, paths: dict[str, Path | None] | None) -> None:
        if not paths:
            return
        for label, path in paths.items():
            if label == "realsense_depth_z16_dir":
                if path is not None and path.is_dir():
                    try:
                        shutil.rmtree(path)
                    except OSError as exc:
                        print(f"[WARN] Failed to delete discarded {label}: {path} ({exc})", flush=True)
                continue
            if path is not None and path.exists():
                try:
                    path.unlink()
                except OSError as exc:
                    print(f"[WARN] Failed to delete discarded {label}: {path} ({exc})", flush=True)

    def _release_realsense_writers(self) -> None:
        if self._realsense_rgb_writer is not None:
            self._realsense_rgb_writer.release()
            self._realsense_rgb_writer = None
        self._realsense_depth_z16_dir = None

    def _open_realsense_writers(
        self,
        task_name: str,
        segment_index: int,
        frame_width: int,
        frame_height: int,
        fps: float,
    ) -> None:
        if not self.realsense_enabled:
            return

        task_dir = self.output_dir / task_name
        base_name = f"recording_{segment_index:03d}"
        video_ext = ".avi" if self.video_codec == "mjpg" else ".mp4"
        depth_z16_dir = task_dir / f"{base_name}_realsense_depth_z16" if self.realsense_save_raw else None

        if self._current_segment_paths is not None:
            self._current_segment_paths["realsense_depth_z16_dir"] = depth_z16_dir
            if not self.realsense_only:
                rgb_path = task_dir / f"{base_name}_realsense_rgb{video_ext}"
                self._current_segment_paths["realsense_rgb"] = rgb_path
                self._realsense_rgb_writer = self.build_writer(
                    rgb_path,
                    frame_width,
                    frame_height,
                    fps,
                )

        if depth_z16_dir is not None:
            depth_z16_dir.mkdir(parents=True, exist_ok=True)
            self._realsense_depth_z16_dir = depth_z16_dir

    def _write_realsense_sample(
        self, frame_index: int, rs_color, rs_depth, frame_width: int, frame_height: int
    ) -> None:
        if not self.realsense_enabled or rs_color is None or rs_depth is None:
            return
        import cv2

        if rs_color.shape[1] != frame_width or rs_color.shape[0] != frame_height:
            rs_color = cv2.resize(rs_color, (frame_width, frame_height))
        if rs_depth.shape[1] != frame_width or rs_depth.shape[0] != frame_height:
            rs_depth = cv2.resize(rs_depth, (frame_width, frame_height), interpolation=cv2.INTER_NEAREST)

        if self._realsense_rgb_writer is not None:
            self._realsense_rgb_writer.write(rs_color)
        if self._realsense_depth_z16_dir is not None:
            z16_path = self._realsense_depth_z16_dir / f"frame_{frame_index:06d}.png"
            if not cv2.imwrite(str(z16_path), rs_depth):
                raise OSError(f"Cannot write depth frame {z16_path}")

    def _start_realsense_capture(self) -> None:
        if not self.realsense_enabled:
            return
        from .realsense_capture import RealsenseCapture

        self._realsense = RealsenseCapture(
            serial_number=self.realsense_serial,
            width=self.realsense_width,
            height=self.realsense_height,
            fps=self.fallback_fps,
        )
        self._realsense.start()

    def _stop_realsense_capture(self) -> None:
        if self._realsense is not None:
            self._realsense.stop()
            self._realsense = None

    def _handle_discard_presses(self, discard_press_count: int) -> None:
        if not self._ensure_vr_buttons_armed():
            return
        while self._discard_count < discard_press_count:
            self._discard_count += 1
            if not self._collection_started or not self._awaiting_decision:
                continue
            self._reject_saved_segment()

    def start_vr_spin(self) -> None:
        import rclpy
        from rclpy.executors import MultiThreadedExecutor

        if self.vr_node is None:
            self.vr_node = self._create_vr_node()

        from piper_ros_control.nodes.piper_controller import PiperController

        self._arm_pose_node = PiperController(
            node_name="vr_raw_recorder_arm_pose",
        )

        self._ros_executor = MultiThreadedExecutor(num_threads=2)
        self._ros_executor.add_node(self.vr_node)
        self._ros_executor.add_node(self._arm_pose_node)

        from hardware.buttons import VRLeftWorkflowButtonTracker

        self._left_workflow_tracker = VRLeftWorkflowButtonTracker()
        self._ros_executor.add_node(self._left_workflow_tracker)
        if self.vr_hand and self.hand_controller:
            self.hand_controller.set_vr_node(self.vr_node)

        def spin_worker() -> None:
            try:
                self._ros_executor.spin()
            except rclpy.executors.ExternalShutdownException:
                pass
            except Exception as exc:
                print(f"[WARN] ROS spin thread exited unexpectedly: {exc}")

        self._spin_thread = threading.Thread(target=spin_worker, daemon=True)
        self._spin_thread.start()
        # Wait for ROS subscriptions to settle before accepting button presses.
        self._vr_buttons_arm_deadline = time.monotonic() + 1.0

    def stop_vr_spin(self) -> None:
        import rclpy

        if self._ros_executor is not None:
            self._ros_executor.shutdown()
            self._ros_executor = None

        if self._left_workflow_tracker is not None:
            self._left_workflow_tracker.destroy_node()
            self._left_workflow_tracker = None
        if self._arm_pose_node is not None:
            try:
                self._arm_pose_node.destroy_node()
            except Exception:
                pass
            self._arm_pose_node = None

        if self.vr_node is not None:
            try:
                self.vr_node.destroy_node()
            except Exception:
                pass
            self.vr_node = None

        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass

        if self._spin_thread is not None:
            self._spin_thread.join(timeout=2.0)
            self._spin_thread = None

    def _get_arm_pose_fields(self, source_ts) -> dict[str, str]:
        node = self._arm_pose_node
        if node is None:
            return empty_arm_pose_fields()
        pose = node.get_end_effector_pose()
        if pose.timestamp <= 0:
            return empty_arm_pose_fields()
        source_ts.arm_host_unix_s = pose.timestamp
        return {
            "arm_x": f"{pose.x:.6f}",
            "arm_y": f"{pose.y:.6f}",
            "arm_z": f"{pose.z:.6f}",
            "arm_roll_deg": f"{pose.roll:.6f}",
            "arm_pitch_deg": f"{pose.pitch:.6f}",
            "arm_yaw_deg": f"{pose.yaw:.6f}",
        }

    def get_vr_sample(self, timestamps: SampleSourceTimestamps):
        raw_text, timestamps.vr_host_recv_unix_s = self.vr_node.take_pose()
        self._last_raw_text = raw_text
        raw_values = parse_raw_vr_pose(raw_text)
        if raw_values is None:
            return None
        return {"raw": raw_text, "values": raw_values}

    def _reset_hold_state(self) -> None:
        self._last_valid_raw_sample: dict[str, object] | None = None
        self._last_valid_hand_frame: dict | None = None
        self._last_valid_source_timestamps: SampleSourceTimestamps | None = None
        self._consecutive_vr_hold = 0
        self._consecutive_manus_hold = 0
        self._total_vr_held = 0
        self._total_manus_held = 0

    @staticmethod
    def _is_valid_raw_sample(raw_sample: dict[str, object] | None) -> bool:
        if raw_sample is None:
            return False
        values = raw_sample.get("values")
        return isinstance(values, list) and len(values) == 6

    def _resolve_sample_with_hold(
        self,
        raw_sample: dict[str, object] | None,
        hand_frame: dict | None,
        source_ts: SampleSourceTimestamps,
    ) -> tuple[dict[str, object], dict | None, bool, bool, SampleSourceTimestamps] | None:
        """Fill brief VR/Manus gaps by holding the last valid sample."""
        vr_held = False
        manus_held = False

        if not self._is_valid_raw_sample(raw_sample):
            if (
                self.max_hold_frames > 0
                and self._last_valid_raw_sample is not None
                and self._consecutive_vr_hold < self.max_hold_frames
            ):
                raw_sample = self._last_valid_raw_sample
                vr_held = True
                self._consecutive_vr_hold += 1
            else:
                return None
        else:
            self._last_valid_raw_sample = {
                "raw": raw_sample["raw"],
                "values": list(raw_sample["values"]),
            }
            self._consecutive_vr_hold = 0

        if not self.vr_dry_run:
            if hand_frame is None:
                if (
                    self.max_hold_frames > 0
                    and self._last_valid_hand_frame is not None
                    and self._consecutive_manus_hold < self.max_hold_frames
                ):
                    hand_frame = self._last_valid_hand_frame
                    manus_held = True
                    self._consecutive_manus_hold += 1
                else:
                    return None
            else:
                self._last_valid_hand_frame = hand_frame
                self._consecutive_manus_hold = 0

        resolved_ts = source_ts
        if (vr_held or manus_held) and self._last_valid_source_timestamps is not None:
            resolved_ts = source_ts.with_held_fields(
                vr_held=vr_held,
                manus_held=manus_held,
                fallback=self._last_valid_source_timestamps,
            )
        self._last_valid_source_timestamps = SampleSourceTimestamps(
            usb_video_host_unix_s=resolved_ts.usb_video_host_unix_s,
            realsense_rgb_host_unix_s=resolved_ts.realsense_rgb_host_unix_s,
            realsense_depth_host_unix_s=resolved_ts.realsense_depth_host_unix_s,
            realsense_rgb_device_ms=resolved_ts.realsense_rgb_device_ms,
            realsense_depth_device_ms=resolved_ts.realsense_depth_device_ms,
            vr_host_recv_unix_s=resolved_ts.vr_host_recv_unix_s,
            manus_host_recv_unix_s=resolved_ts.manus_host_recv_unix_s,
            arm_host_unix_s=resolved_ts.arm_host_unix_s,
        )

        if vr_held:
            self._total_vr_held += 1
        if manus_held:
            self._total_manus_held += 1
        return raw_sample, hand_frame, vr_held, manus_held, resolved_ts

    def _record_skip_reason(self, raw_sample: dict[str, object] | None, hand_frame: dict | None) -> None:
        self._skipped_incomplete_frames += 1
        if raw_sample is None:
            if self._last_raw_text is None or str(self._last_raw_text).isspace():
                self._skip_missing_raw += 1
            else:
                self._skip_invalid_raw += 1
        if hand_frame is None and not self.vr_dry_run:
            self._skip_missing_hand += 1

        now = time.monotonic()
        if now < self._next_skip_report_time:
            return
        self._next_skip_report_time = now + 1.0
        if self.vr_dry_run:
            print(
                "[WARN] Recording is active but frames are being skipped: "
                f"missing_raw={self._skip_missing_raw}, invalid_raw={self._skip_invalid_raw}, "
                f"latest_raw={self._last_raw_text!r}",
                flush=True,
            )
        else:
            print(
                "[WARN] Recording is active but frames are being skipped: "
                f"missing_raw={self._skip_missing_raw}, invalid_raw={self._skip_invalid_raw}, "
                f"missing_manus={self._skip_missing_hand}, latest_raw={self._last_raw_text!r}",
                flush=True,
            )

    def _open_segment(
        self, task_name: str, segment_index: int, frame_width: int, frame_height: int, fps: float
    ) -> None:

        if self.hand_controller is not None and self.reset_open_seconds > 0:
            print(
                f"[INFO] Segment {segment_index:03d} start: resetting soft hand to fully open "
                f"({self.reset_open_seconds:g}s) before recording.",
                flush=True,
            )
            self.hand_controller.reset_open(hold_seconds=self.reset_open_seconds)

        task_dir, csv_path, video_ts_path, mp4_path = self.build_output_paths(task_name, segment_index)
        self._task_dir = task_dir
        self._current_segment_paths = {
            "csv": csv_path,
            "video_ts": video_ts_path,
            "mp4": mp4_path,
        }
        snapshot = csv_path.with_name(csv_path.stem + "_control.json")
        control = {
            "mode": "vr" if self.vr_hand else "manus",
            "prompts": self.prompts,
            "fps": fps,
            "pose_only": self.vr_dry_run,
            **self.control_config,
            "calibration": self._vr_calib,
        }
        with snapshot.open("x", encoding="utf-8") as stream:
            json.dump(control, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        self._current_segment_paths["control"] = snapshot
        self._writer = self.build_writer(mp4_path, frame_width, frame_height, fps)
        self._open_realsense_writers(task_name, segment_index, frame_width, frame_height, fps)
        self._csv_file = csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(
            self._csv_file,
            fieldnames=VR_FIELDS if self.vr_hand else RAW_VR_CSV_FIELDS,
            quoting=csv.QUOTE_NONNUMERIC,
        )
        self._csv_writer.writeheader()

        self._video_ts_file = video_ts_path.open("w", newline="", encoding="utf-8")
        self._video_ts_writer = csv.DictWriter(self._video_ts_file, fieldnames=SOURCE_VIDEO_TIMESTAMP_FIELDS)
        self._video_ts_writer.writeheader()

        self._csv_rows_buffer = []
        self._video_ts_rows_buffer = []
        self._frame_index = 0
        self._skipped_incomplete_frames = 0
        self._skip_missing_raw = 0
        self._skip_invalid_raw = 0
        self._skip_missing_hand = 0
        self._next_skip_report_time = 0.0
        self._reset_hold_state()
        self._recording_active = True
        if self.auto_save_seconds > 0 and fps > 0:
            self._segment_target_frames = max(1, int(round(self.auto_save_seconds * fps)))
        else:
            self._segment_target_frames = None
        if self.auto_save_seconds > 0:
            self._next_auto_save_time = time.monotonic() + self.auto_save_seconds
        else:
            self._next_auto_save_time = None
        if self._segment_target_frames is not None:
            print(
                f"[INFO] Segment {segment_index:03d} target synced frames: {self._segment_target_frames} "
                f"(~{self.auto_save_seconds:g}s @ {fps:.2f}fps when the input streams stay in sync)"
            )
        print(f"Started segment {segment_index:03d}")
        print(f"[INFO] Segment {segment_index:03d} started (t=0s)", flush=True)
        self._reset_prompt_state()
        if self.vr_node is not None and self._vr_buttons_armed:
            self._trigger_count = self._counts()[3]
        if self.prompts:
            print(
                f"[INFO] Prompt 1/{len(self.prompts)}: {self.prompts[0]}",
                flush=True,
            )

        self._print_prompt_controls()
        feedback.beep()

    def _write_current_sample(
        self,
        timestamp_s: float,
        raw_sample: dict[str, object] | None,
        frame,
        hand_frame: dict | None,
        *,
        source_ts: SampleSourceTimestamps,
        rs_color=None,
        rs_depth=None,
    ) -> None:
        if not self._recording_active or self._csv_writer is None:
            return
        if self._video_ts_writer is None or self._writer is None:
            return

        arm_fields = self._get_arm_pose_fields(source_ts)
        resolved = self._resolve_sample_with_hold(raw_sample, hand_frame, source_ts)
        if resolved is None:
            self._record_skip_reason(raw_sample, hand_frame)
            return
        raw_sample, hand_frame, vr_held, manus_held, resolved_ts = resolved

        raw_values = raw_sample["values"]
        if not isinstance(raw_values, list) or len(raw_values) != 6:
            self._record_skip_reason(raw_sample, hand_frame)
            return

        row = {
            "timestamp_unix_s": f"{timestamp_s:.6f}",
            "prompt_text": self._current_prompt_text(),
            "vr_held": int(vr_held),
            "manus_held": int(manus_held),
            "vr_right_raw": str(raw_sample["raw"]),
            "raw_x": f"{raw_values[0]:.6f}",
            "raw_y": f"{raw_values[1]:.6f}",
            "raw_z": f"{raw_values[2]:.6f}",
            "raw_roll_deg": f"{raw_values[3]:.6f}",
            "raw_pitch_deg": f"{raw_values[4]:.6f}",
            "raw_yaw_deg": f"{raw_values[5]:.6f}",
        }
        row.update(arm_fields)
        if self.vr_hand:
            row["gesture"] = str(gesture_code_from_hand_frame(hand_frame)) if hand_frame else ""
            row["soft_hand_message"] = (hand_frame or {}).get("message", "")
        else:
            row.update(soft_hand_frame_to_csv_fields(hand_frame))
        row.update(resolved_ts.to_csv_fields())
        frame_height, frame_width = frame.shape[:2]
        self._writer.write(frame)
        self._write_realsense_sample(
            self._frame_index,
            rs_color,
            rs_depth,
            frame_width,
            frame_height,
        )
        self._csv_rows_buffer.append(row)
        self._video_ts_rows_buffer.append(
            {
                "frame_index": self._frame_index,
                "timestamp_unix_s": f"{timestamp_s:.6f}",
                **resolved_ts.to_csv_fields(),
            }
        )
        self._frame_index += 1
        reached_target = (
            self._segment_target_frames is not None and self._frame_index >= self._segment_target_frames
        )
        if self._frame_index % 30 == 0:
            print(f"[INFO] Segment {self._segment_index:03d} stored frames: {self._frame_index}", flush=True)
            # The final frame already has stop and save cues.
            if not reached_target:
                feedback.beep()

        if reached_target:
            print(
                f"[INFO] Segment {self._segment_index:03d} auto-save at "
                f"{self._frame_index} synced frames (~{self.auto_save_seconds:g}s)",
                flush=True,
            )
            self._complete_segment_and_wait()

    def _close_segment(self) -> None:

        segment_paths = self._current_segment_paths
        was_active = self._recording_active
        synced_frames = self._frame_index
        vr_held_frames = self._total_vr_held
        manus_held_frames = self._total_manus_held
        self._release_realsense_writers()
        super()._close_segment()
        if was_active:
            print(
                f"[INFO] Segment saved {synced_frames} synced frames "
                "(CSV, video_timestamps, mp4, RealSense RGB/z16 are 1:1)",
                flush=True,
            )
            if self.max_hold_frames > 0 and (vr_held_frames > 0 or manus_held_frames > 0):
                print(
                    f"[INFO] Hold-last filled brief gaps: vr_held={vr_held_frames}, "
                    f"manus_held={manus_held_frames} (max_hold_frames={self.max_hold_frames})",
                    flush=True,
                )
        if was_active and segment_paths is not None:
            if segment_paths.get("realsense_rgb") is not None:
                print(f"Saved RealSense RGB: {segment_paths['realsense_rgb']}", flush=True)
            if segment_paths.get("realsense_depth_z16_dir") is not None:
                print(
                    f"Saved RealSense z16 depth PNGs: {segment_paths['realsense_depth_z16_dir']}", flush=True
                )
        if not was_active or segment_paths is None:
            return
        csv_path = segment_paths.get("csv")
        if csv_path is None:
            return
        try:
            self._append_predicted_pose(Path(csv_path))
        except Exception as exc:  # noqa: BLE001 - keep recording loop alive
            print(f"[ERROR] Post-processing failed for {csv_path}: {exc}", flush=True)

    def _write_task_metadata_yaml(self, task_name: str, capture) -> None:
        super()._write_task_metadata_yaml(task_name, capture)
        if self.realsense_enabled and self._realsense is not None:
            intrinsics = self._realsense.get_intrinsics()
            if intrinsics is not None:
                path = self.output_dir / task_name / TASK_METADATA_FILENAME
                lines = [
                    "realsense:",
                    "  enabled: true",
                    f"  only: {str(self.realsense_only).lower()}",
                    f"  serial_number: {json.dumps(intrinsics.serial_number)}",
                    f"  model: {json.dumps(intrinsics.model)}",
                    f"  width: {intrinsics.width}",
                    f"  height: {intrinsics.height}",
                    f"  fx: {intrinsics.fx}",
                    f"  fy: {intrinsics.fy}",
                    f"  ppx: {intrinsics.ppx}",
                    f"  ppy: {intrinsics.ppy}",
                    f"  depth_scale: {intrinsics.depth_scale}",
                    f"  save_depth_z16_png: {str(self.realsense_save_raw).lower()}",
                ]
                try:
                    with path.open("a", encoding="utf-8") as metadata_file:
                        metadata_file.write("\n".join(lines) + "\n")
                    print(f"[INFO] Appended RealSense metadata to {path}", flush=True)
                except OSError as exc:
                    print(f"[WARN] Failed to append RealSense metadata to {path}: {exc}", flush=True)
        self._append_thumb_params_to_metadata(task_name)
        self._append_prompts_to_metadata(task_name)
        self._append_source_timestamp_metadata(task_name)

    def _append_source_timestamp_metadata(self, task_name: str) -> None:
        path = self.output_dir / task_name / TASK_METADATA_FILENAME
        lines = [
            "source_timestamps:",
            "  scheme: per_source_host_unix_s",
            "  timestamp_unix_s: primary video host receive time (usb or realsense rgb)",
            "  usb_video_host_unix_s: host wall clock right after USB capture.read()",
            "  realsense_rgb_host_unix_s: host wall clock when RealSense RGB frame returned",
            "  realsense_depth_host_unix_s: host wall clock when RealSense depth frame returned",
            "  realsense_rgb_device_ms: RealSense device clock for RGB frame (not unix time)",
            "  realsense_depth_device_ms: RealSense device clock for depth frame (not unix time)",
            "  vr_host_recv_unix_s: host wall clock when VR ROS callback received the pose",
            "  manus_host_recv_unix_s: Manus packet receipt time or VR hand update time",
            "  arm_host_unix_s: host wall clock when the arm callback received /end_pose",
            "  sync_span_ms: max-min spread among host unix timestamps in the same row",
            f"  max_hold_frames: {self.max_hold_frames}",
        ]
        try:
            with path.open("a", encoding="utf-8") as metadata_file:
                metadata_file.write("\n".join(lines) + "\n")
            print(f"[INFO] Appended source timestamp metadata to {path}", flush=True)
        except OSError as exc:
            print(f"[WARN] Failed to append source timestamp metadata to {path}: {exc}", flush=True)

    def _append_prompts_to_metadata(self, task_name: str) -> None:
        if not self.prompts:
            return
        path = self.output_dir / task_name / TASK_METADATA_FILENAME
        lines = ["prompts:"]
        for text in self.prompts:
            lines.append(f"  - {json.dumps(text)}")
        try:
            with path.open("a", encoding="utf-8") as metadata_file:
                metadata_file.write("\n".join(lines) + "\n")
            print(f"[INFO] Appended prompts to {path}", flush=True)
        except OSError as exc:
            print(f"[WARN] Failed to append prompts to {path}: {exc}", flush=True)

    def _append_thumb_params_to_metadata(self, task_name: str) -> None:
        """Append the thumb default input-angle constants to task_metadata.yaml."""
        module = getattr(self.hand_controller, "_module", None)
        if module is None:
            return
        path = self.output_dir / task_name / TASK_METADATA_FILENAME
        lines = ["thumb_default_input_degrees:"]
        for key in THUMB_DEFAULT_INPUT_PARAM_KEYS:
            value = getattr(module, key, None)
            if value is None:
                continue
            lines.append(f"  {key}: {value}")
        if len(lines) == 1:
            return
        try:
            with path.open("a", encoding="utf-8") as metadata_file:
                metadata_file.write("\n".join(lines) + "\n")
            print(f"[INFO] Appended thumb default params to {path}", flush=True)
        except OSError as exc:
            print(f"[WARN] Failed to append thumb params to {path}: {exc}", flush=True)

    def _append_predicted_pose(self, csv_path: Path) -> None:
        """Collection mode: append predicted arm TCP pose mapped from the VR pose."""
        if self._vr_calib is None:
            print("[INFO] Raw capture only. No arm transform configured.")
            return
        with csv_path.open("r", newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            input_fields = list(reader.fieldnames or [])
            rows = list(reader)

        output_fields = input_fields + [f for f in PREDICTED_POSE_CSV_FIELDS if f not in input_fields]

        predicted_count = 0
        for row in rows:
            try:
                vr_pose = [float(row[name]) for name in RAW_VR_FIELD_NAMES]
                predicted = vr_pose_to_arm_pose(vr_pose, self._vr_calib)
            except (TypeError, ValueError, KeyError):
                predicted = None
            if predicted is None:
                for field in PREDICTED_POSE_CSV_FIELDS:
                    row[field] = ""
            else:
                for field, value in zip(PREDICTED_POSE_CSV_FIELDS, predicted):
                    row[field] = f"{value:.6f}"
                predicted_count += 1

        with csv_path.with_suffix(".csv.tmp").open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=output_fields, quoting=csv.QUOTE_NONNUMERIC)
            writer.writeheader()
            writer.writerows(rows)
        csv_path.with_suffix(".csv.tmp").replace(csv_path)

        print(
            f"[COLLECT] Appended predicted arm pose columns "
            f"({', '.join(PREDICTED_POSE_CSV_FIELDS)}) to {csv_path} "
            f"[{predicted_count}/{len(rows)} frames mapped].",
            flush=True,
        )
