"""One capture loop for both VR-button and glove control."""

from __future__ import annotations

import os
import textwrap
import time
from collections import deque
from pathlib import Path

from . import feedback
from .mapping import dock_calibration
from .processing import (
    PipelineResult,
    SmoothIkConfig,
    create_arm_ik,
    process_pose_csv_to_smooth_joint,
)
from .session import Session, primary_sample_timestamp_unix_s
from .source_timestamps import SampleSourceTimestamps
from .video import sanitize_task_name


def _opencv_gui_available() -> bool:
    import cv2

    if not os.getenv("DISPLAY") and not os.getenv("WAYLAND_DISPLAY"):
        return False
    try:
        cv2.namedWindow("__opencv_gui_probe__", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("__opencv_gui_probe__")
        return True
    except cv2.error:
        return False


class Recorder(Session):
    def __init__(
        self,
        *args,
        pipeline_config: SmoothIkConfig | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.pipeline_config = pipeline_config or SmoothIkConfig()

        self._post_capture_phase: str | None = None
        self._processing = False

        self._pending_joint_csv_path: Path | None = None
        self._arm_ik = None

    def _align_at_startup(self) -> bool:
        """Lock one reference per run, using only fresh right-controller messages."""
        import rclpy

        print(
            "[Alignment] Keep the right-hand collector still in its dock for about 0.5 seconds. "
            "Keep the controller in view of the headset.",
            flush=True,
        )
        window = deque()
        reminder = time.monotonic() + 5
        while not self._quit_requested and rclpy.ok():
            if time.monotonic() >= reminder:
                print(
                    "[Alignment] Waiting for stable poses. Check the VR login and right-controller tracking.",
                    flush=True,
                )
                reminder = time.monotonic() + 10
            ts = SampleSourceTimestamps()
            sample = self.get_vr_sample(ts)
            stamp = ts.vr_host_recv_unix_s
            if stamp is None:
                time.sleep(0.005)
                continue
            if sample is None or not any(sample["values"]):
                window.clear()
                continue
            if window and not 0 < stamp - window[-1][0] <= 0.15:
                window.clear()
            window.append((stamp, sample["values"]))
            # Slower senders need a longer window to deliver twelve samples.
            while len(window) > 12 and stamp - window[1][0] >= 0.5:
                window.popleft()
            if len(window) < 12 or stamp - window[0][0] < 0.5:
                continue
            calib = dock_calibration([pose for _, pose in window])
            if calib is not None:
                self._vr_calib = calib
                print(
                    "[Alignment] Aligned to the Piper pose with all six joints at zero. "
                    "All episodes in this session share this reference. Wait for the left controller.",
                    flush=True,
                )
                return True
        return False

    def _get_arm_ik(self):
        if self._arm_ik is None:
            print("[PIPELINE] Initializing Arm_IK solver (first use)...", flush=True)
            self._arm_ik = create_arm_ik(self.pipeline_config)
        return self._arm_ik

    def _reset_post_capture_state(self) -> None:
        self._post_capture_phase = None
        self._pending_joint_csv_path = None

    def _delete_pending_joint_csv(self) -> None:
        path = self._pending_joint_csv_path
        if path is not None and path.is_file():
            try:
                path.unlink()
            except OSError as exc:
                print(f"[WARN] Failed to delete joint CSV {path}: {exc}", flush=True)
        self._pending_joint_csv_path = None

    def _processing_hint(self):
        if self._pending_joint_csv_path:
            return "Joint CSV saved"
        if self._vr_calib is None:
            return "Raw recording. No VR-to-arm transform loaded."
        return "Left LG: smooth pose, solve IK and smooth joints"

    def _complete_segment_and_wait(self) -> None:
        if not self._recording_active:
            return
        feedback.beep()  # Stop recording, then signal again when files are closed.
        saved_index = self._segment_index
        saved_paths = dict(self._current_segment_paths) if self._current_segment_paths else None
        self._close_segment()
        self._awaiting_decision = True
        self._pending_saved_index = saved_index
        self._pending_saved_paths = saved_paths
        self._post_capture_phase = "choose"
        self._pending_joint_csv_path = None
        self._sync_vr_button_baselines()
        print(
            f"[INFO] Segment {saved_index:03d} captured.\n"
            f"  {self._processing_hint()}\n"
            "  Left X  Keep this episode and start the next one.\n"
            "  Left Y  Discard this episode and record it again.",
            flush=True,
        )

        feedback.beep()

    def _accept_saved_segment(self) -> None:
        if not self._awaiting_decision or self._pending_saved_index is None:
            return
        print(
            f"[INFO] Accepted segment {self._pending_saved_index:03d}. "
            f"Starting segment {self._segment_index:03d}.",
            flush=True,
        )
        self._awaiting_decision = False
        self._pending_saved_index = None
        self._pending_saved_paths = None
        self._reset_post_capture_state()
        self._sync_vr_button_baselines()
        self._open_next_segment()

    def _reject_saved_segment(self) -> None:
        if not self._awaiting_decision or self._pending_saved_index is None:
            return
        saved_index = self._pending_saved_index
        self._delete_segment_files(self._pending_saved_paths)
        self._delete_pending_joint_csv()
        self._segment_index = saved_index
        print(
            f"[INFO] Discarded segment {saved_index:03d}. Re-recording segment {saved_index:03d}.",
            flush=True,
        )
        self._awaiting_decision = False
        self._pending_saved_index = None
        self._pending_saved_paths = None
        self._reset_post_capture_state()
        self._sync_vr_button_baselines()
        self._open_next_segment()

    def _handle_save_button(
        self,
        save_press_count: int,
        task_name: str,
        frame_width: int,
        frame_height: int,
        fps: float,
    ) -> None:
        if not self._ensure_vr_buttons_armed() or self._processing:
            return
        while self._save_count < save_press_count:
            self._save_count += 1
            if self._awaiting_decision:
                self._accept_saved_segment()
            elif not self._collection_started and not self._recording_active:
                self._collection_started = True
                self._remember_recording_context(task_name, frame_width, frame_height, fps)
                self._open_segment(task_name, self._segment_index, frame_width, frame_height, fps)

    def _handle_side_button(self, press_count: int) -> None:
        if not self._ensure_vr_buttons_armed() or self._processing:
            return
        if not self._awaiting_decision or self._post_capture_phase is None:
            return
        while self._side_count < press_count:
            self._side_count += 1
            if self._post_capture_phase == "choose":
                self._run_process_pipeline()

    def _run_process_pipeline(self) -> None:
        if self._vr_calib is None:
            print("[INFO] Offline IK requires an existing transform.")
            return
        if self._pending_saved_paths is None:
            return
        pose_csv = self._pending_saved_paths.get("csv")
        if pose_csv is None or not Path(pose_csv).is_file():
            print("[ERROR] Pending pose CSV not found for pipeline processing.", flush=True)
            feedback.beep(3, 0.15)
            return

        pose_csv = Path(pose_csv)
        joint_csv = pose_csv.with_name(f"{pose_csv.stem}_joint.csv")
        self._processing = True
        print(
            f"[PIPELINE] Segment {self._pending_saved_index:03d}: smooth pose -> IK -> smooth joint ...",
            flush=True,
        )
        try:
            result = process_pose_csv_to_smooth_joint(
                pose_csv,
                joint_csv,
                self._get_arm_ik(),
                self.pipeline_config,
            )
            self._pending_joint_csv_path = joint_csv
            self._post_capture_phase = "processed"
            self._sync_vr_button_baselines()
            self._print_pipeline_result(result)
            print(
                "[INFO] Pipeline done. Accept or discard this recording.",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] Pipeline failed: {exc}", flush=True)
            feedback.beep(3, 0.15)
        else:
            feedback.beep(2, 0.12)
        finally:
            self._processing = False

    def _print_pipeline_result(self, result: PipelineResult) -> None:
        print(
            f"[PIPELINE] rows={result.pose_rows}, pose_outliers={result.pose_outliers}, "
            f"ik_failures={result.ik_failures}, joint_outliers={result.joint_outliers} -> "
            f"{result.joint_csv_path.name}",
            flush=True,
        )

    def _draw_status_overlay(self, frame):
        import cv2

        display = frame.copy()
        start, discard, trigger = "Left X", "Left Y", "Left LT"
        if self._recording_active:
            labels = [
                f"Recording {self._segment_index:03d} | {self._frame_index} frames",
                f"{self._current_prompt_index + 1}/{len(self.prompts)}  {self._current_prompt_text()}",
                f"{trigger}: "
                + ("next prompt" if self._current_prompt_index + 1 < len(self.prompts) else "end recording"),
            ]
        elif self._awaiting_decision:
            labels = [
                f"{start}: accept + next | {discard}: discard + retry",
                self._processing_hint(),
            ]
        else:
            labels = [f"{start}: start recording"]
        width = max(12, (display.shape[1] - 24) // 11)
        lines = [line for label in labels for line in textwrap.wrap(label, width)]
        for i, text in enumerate(lines):
            cv2.putText(display, text, (12, 25 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        return display

    def _ensure_vr_buttons_armed(self) -> bool:
        if self._vr_buttons_armed:
            return True
        if time.monotonic() < self._vr_buttons_arm_deadline:
            return False
        self._sync_vr_button_baselines()
        self._vr_buttons_armed = True
        print(
            "[Recording] Left controller ready. Press X to start the first episode.",
            flush=True,
        )
        return True

    def run(self, task_name: str, preview: bool = True) -> None:
        import cv2
        import rclpy

        if self.realsense_enabled:
            from .realsense_capture import depth_to_visual_bgr
        if preview and not _opencv_gui_available():
            print(
                "[WARN] OpenCV preview unavailable. Recording without preview.",
                flush=True,
            )
            preview = False

        task_name = sanitize_task_name(task_name)
        self._segment_index = self._next_available_segment_index(task_name)
        if self._segment_index > 1:
            print(
                f"[INFO] Existing files in '{task_name}'. Continuing at recording_{self._segment_index:03d}."
            )
        capture = None
        rclpy.init()
        try:
            if self.arm_reset_home:
                self._reset_arm_to_home()
            self.start_vr_spin()
            self.start_esc_listener()
            if self.auto_align and not self._align_at_startup():
                return
            if self.realsense_only:
                if not self.realsense_enabled:
                    raise RuntimeError("realsense_only mode requires --realsense")
                self._start_realsense_capture()
                self._write_task_metadata_yaml(task_name, None)
                fps = self.fallback_fps if self.fallback_fps > 0 else 30.0
                frame_interval = 1.0 / fps
                rs_color, rs_depth = None, None
                if self._realsense is not None:
                    rs_sample = self._realsense.read()
                    if rs_sample is not None:
                        rs_color = rs_sample.color
                        rs_depth = rs_sample.depth
                if rs_color is None:
                    raise RuntimeError("RealSense opened but did not return an initial RGB frame")
                frame_width = self.realsense_width
                frame_height = self.realsense_height
                if self.width > 0 and self.height > 0:
                    frame_width = self.width
                    frame_height = self.height
                    rs_color = cv2.resize(rs_color, (frame_width, frame_height))
                print(
                    f"[INFO] Recorder tick rate: {fps:.2f} Hz "
                    f"(RealSense RGB/depth + VR + soft hand on same timestamp; no USB camera)"
                )
            else:
                capture = self.open_capture()
                if self.realsense_enabled:
                    self._start_realsense_capture()
                self._write_task_metadata_yaml(task_name, capture)

                source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
                fps = (
                    self.fallback_fps if self.fallback_fps > 0 else (source_fps if source_fps > 1.0 else 30.0)
                )
                frame_interval = 1.0 / fps

                ok, frame = capture.read()
                if not ok or frame is None:
                    raise RuntimeError("Video source opened but did not return an initial frame")

                frame_height, frame_width = frame.shape[:2]
                if self.width > 0 and self.height > 0:
                    frame_width = self.width
                    frame_height = self.height
                    frame = cv2.resize(frame, (frame_width, frame_height))

                if self.realsense_enabled:
                    print(
                        f"[INFO] Recorder tick rate: {fps:.2f} Hz "
                        f"(USB camera + RealSense RGB/depth + VR + soft hand on same timestamp)"
                    )
                else:
                    print(
                        f"[INFO] Recorder tick rate: {fps:.2f} Hz (camera + VR + soft hand on same timestamp)"
                    )

            next_tick = time.perf_counter()

            while not self._quit_requested:
                save, discard, side, trigger = self._counts()
                self._handle_save_button(save, task_name, frame_width, frame_height, fps)
                self._handle_side_button(side)
                self._handle_discard_presses(discard)
                self._handle_prompt_trigger_presses(trigger)

                rs_color = None
                rs_depth = None
                source_ts = SampleSourceTimestamps()
                if self.realsense_only:
                    if self._realsense is not None:
                        rs_sample = self._realsense.read()
                        if rs_sample is not None:
                            rs_color = rs_sample.color
                            rs_depth = rs_sample.depth
                            source_ts.realsense_rgb_host_unix_s = rs_sample.host_unix_s
                            source_ts.realsense_depth_host_unix_s = rs_sample.host_unix_s
                            source_ts.realsense_rgb_device_ms = rs_sample.color_device_ms
                            source_ts.realsense_depth_device_ms = rs_sample.depth_device_ms
                            source_ts.usb_video_host_unix_s = rs_sample.host_unix_s
                    if rs_color is None or rs_depth is None:
                        if self._recording_active:
                            print(
                                "[ERROR] RealSense stream lost during recording. Stopping segment.",
                                flush=True,
                            )
                            feedback.beep(4, 0.18)
                        break
                    current_frame = rs_color
                    if self.width > 0 and self.height > 0:
                        current_frame = cv2.resize(current_frame, (frame_width, frame_height))
                else:
                    ok, current_frame = capture.read()
                    source_ts.usb_video_host_unix_s = time.time()
                    if not ok or current_frame is None:
                        if self._recording_active:
                            print(
                                "[ERROR] Camera stream lost during recording. Stopping segment.",
                                flush=True,
                            )
                            feedback.beep(4, 0.18)
                        break

                    if self.width > 0 and self.height > 0:
                        current_frame = cv2.resize(current_frame, (frame_width, frame_height))

                    if self._realsense is not None:
                        rs_sample = self._realsense.read()
                        if rs_sample is not None:
                            rs_color = rs_sample.color
                            rs_depth = rs_sample.depth
                            source_ts.realsense_rgb_host_unix_s = rs_sample.host_unix_s
                            source_ts.realsense_depth_host_unix_s = rs_sample.host_unix_s
                            source_ts.realsense_rgb_device_ms = rs_sample.color_device_ms
                            source_ts.realsense_depth_device_ms = rs_sample.depth_device_ms
                        if self._recording_active and (rs_color is None or rs_depth is None):
                            print(
                                "[ERROR] RealSense stream lost during recording. Stopping segment.",
                                flush=True,
                            )
                            feedback.beep(4, 0.18)
                            break

                timestamp_s = primary_sample_timestamp_unix_s(source_ts)
                pose = self.get_vr_sample(source_ts)
                hand_frame = (
                    self.hand_controller.tick(timestamp_unix_s=timestamp_s)
                    if self.hand_controller is not None
                    else None
                )
                if self.hand_controller is not None:
                    source_ts.manus_host_recv_unix_s = self.hand_controller.last_manus_recv_unix_s

                if not self._processing:
                    self._write_current_sample(
                        timestamp_s,
                        pose,
                        current_frame,
                        hand_frame,
                        source_ts=source_ts,
                        rs_color=rs_color,
                        rs_depth=rs_depth,
                    )

                if preview:
                    display_frame = self._draw_status_overlay(current_frame)
                    cv2.imshow("VR Pose Recorder", display_frame)
                    if self.realsense_enabled and rs_depth is not None and not self.realsense_only:
                        if rs_color is not None:
                            cv2.imshow("RealSense RGB", rs_color)
                        cv2.imshow("RealSense Depth", depth_to_visual_bgr(rs_depth))
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        self._quit_requested = True
                        break

                next_tick += frame_interval
                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
                else:
                    next_tick = time.perf_counter()

            if self._recording_active:
                self._close_segment()
        finally:
            if capture is not None:
                capture.release()
            self._stop_realsense_capture()
            if self._recording_active:
                self._close_segment()
            if self._esc_listener is not None:
                try:
                    self._esc_listener.stop()
                except Exception:
                    pass
            if self._esc_listener_stop is not None:
                try:
                    self._esc_listener_stop()
                except Exception:
                    pass
            if self._esc_listener_thread is not None:
                self._esc_listener_thread.join(timeout=1.0)
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
            self.stop_vr_spin()
