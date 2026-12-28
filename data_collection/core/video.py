from __future__ import annotations

import re
import shutil
import subprocess
import threading
from pathlib import Path

DEFAULT_CAMERA_BRIGHTNESS = 64.0
DEFAULT_CAMERA_EXPOSURE = 400.0

TASK_METADATA_FILENAME = "task_metadata.yaml"


def _yaml_quote_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def sanitize_task_name(task_name: str) -> str:
    cleaned = task_name.strip().replace(" ", "_")
    cleaned = "".join(ch for ch in cleaned if ch.isalnum() or ch in {"_", "-"})
    return cleaned or "unnamed_task"


class VideoRecorder:
    def __init__(
        self,
        source: int | str,
        output_dir: Path,
        fallback_fps: float,
        width: int = 0,
        height: int = 0,
        auto_save_seconds: float = 8.0,
        video_codec: str = "mp4v",
        brightness: float | None = None,
        exposure: float | None = None,
    ):
        self.source = source
        self.output_dir = output_dir
        self.fallback_fps = fallback_fps
        self.width = width
        self.height = height

        self.auto_save_seconds = auto_save_seconds
        self.video_codec = video_codec.lower()
        self.brightness = brightness
        self.exposure = exposure
        self._v4l2_exposure_applied = False
        self.vr_node = None
        self._spin_thread: threading.Thread | None = None
        self._esc_listener = None
        self._esc_listener_stop = None
        self._esc_listener_backend = "none"
        self._esc_listener_thread: threading.Thread | None = None
        self._recording_active = False
        self._segment_index = 1
        self._task_dir: Path | None = None
        self._capture = None
        self._writer = None
        self._csv_file = None
        self._csv_writer = None
        self._video_ts_file = None
        self._video_ts_writer = None
        self._csv_rows_buffer: list[dict] = []
        self._video_ts_rows_buffer: list[dict] = []
        self._frame_index = 0
        self._segment_target_frames: int | None = None
        self._current_segment_paths: dict[str, Path] | None = None
        self._side_count = 0
        self._save_count = 0

        self._quit_requested = False

        self._next_auto_save_time: float | None = None

    def start_esc_listener(self) -> None:
        try:
            from pynput import keyboard as pynput_keyboard
        except (ImportError, OSError):
            pynput_keyboard = None

        if pynput_keyboard is not None:

            def on_press(key):
                if key == pynput_keyboard.Key.esc:
                    self._quit_requested = True
                    return False
                return None

            self._esc_listener = pynput_keyboard.Listener(on_press=on_press)
            self._esc_listener.daemon = True
            self._esc_listener.start()
            self._esc_listener_backend = "pynput"
            return

        try:
            from sshkeyboard import listen_keyboard, stop_listening
        except (ImportError, OSError):
            self._esc_listener = None
            self._esc_listener_stop = None
            print("[WARN] Esc listener unavailable (missing pynput/sshkeyboard). Use Ctrl+C to stop.")
            return

        def on_press(key: str):
            if key == "esc":
                self._quit_requested = True
                stop_listening()

        def run_listener():
            listen_keyboard(on_press=on_press)

        self._esc_listener_thread = threading.Thread(target=run_listener, daemon=True)
        self._esc_listener_thread.start()
        self._esc_listener_stop = stop_listening
        self._esc_listener_backend = "sshkeyboard"

    def _create_vr_node(self):
        import rclpy
        from hardware.vr_input import VRInputManager

        node = VRInputManager()
        node.get_logger().set_level(rclpy.logging.LoggingSeverity.WARN)
        return node

    def _next_available_segment_index(self, task_name: str) -> int:
        """Scan the task folder and return the next free recording index.

        Existing ``recording_NNN`` files are never overwritten: we continue
        numbering from the highest index already present + 1.
        """
        task_dir = self.output_dir / task_name
        if not task_dir.exists():
            return 1
        pattern = re.compile(r"^(?:joint_)?recording_(\d+)(?:_|\.)")
        max_index = 0
        for entry in task_dir.iterdir():
            match = pattern.match(entry.name)
            if match:
                max_index = max(max_index, int(match.group(1)))
        return max_index + 1

    def build_output_paths(self, task_name: str, segment_index: int) -> tuple[Path, Path, Path, Path]:
        task_dir = self.output_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        base_name = f"recording_{segment_index:03d}"
        video_ext = ".avi" if self.video_codec == "mjpg" else ".mp4"
        return (
            task_dir,
            task_dir / f"{base_name}.csv",
            task_dir / f"{base_name}_video_timestamps.csv",
            task_dir / f"{base_name}{video_ext}",
        )

    def open_capture(self):
        import cv2

        if isinstance(self.source, int) and self.exposure is not None:
            self._v4l2_exposure_applied = self._set_v4l2_manual_exposure()

        capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")

        # For camera sources, request target FPS explicitly.
        if isinstance(self.source, int):
            capture.set(cv2.CAP_PROP_FPS, float(self.fallback_fps))
            if self.brightness is not None or self.exposure is not None:
                self._lock_camera_settings(capture, cv2)
            actual_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            print(
                f"[INFO] Camera FPS requested={self.fallback_fps:.2f}, reported={actual_fps:.2f}",
                flush=True,
            )
        return capture

    def _set_v4l2_manual_exposure(self) -> bool:
        v4l2_ctl = shutil.which("v4l2-ctl")
        if v4l2_ctl is None:
            print("[WARN] v4l2-ctl not found; falling back to OpenCV exposure control.", flush=True)
            return False

        device = f"/dev/video{self.source}"
        exposure_value = int(round(float(self.exposure)))
        set_cmd = [
            v4l2_ctl,
            "-d",
            device,
            "--set-ctrl=auto_exposure=1",
            f"--set-ctrl=exposure_time_absolute={exposure_value}",
        ]
        try:
            subprocess.run(set_cmd, check=True, capture_output=True, text=True)
            result = subprocess.run(
                [v4l2_ctl, "-d", device, "--get-ctrl=auto_exposure,exposure_time_absolute"],
                check=True,
                capture_output=True,
                text=True,
            )
            print("[INFO] V4L2 manual exposure locked:", flush=True)
            print(result.stdout.strip(), flush=True)
            return True
        except subprocess.CalledProcessError as exc:
            error_text = (exc.stderr or exc.stdout or str(exc)).strip()
            print(f"[WARN] Failed to set V4L2 manual exposure on {device}: {error_text}", flush=True)
            print("[WARN] Falling back to OpenCV exposure control.", flush=True)
            return False

    def _lock_camera_settings(self, capture, cv2) -> None:
        # V4L2 cameras often need auto controls disabled before manual settings stay stable.
        for prop, value, name in (
            (cv2.CAP_PROP_AUTO_EXPOSURE, 0.25, "auto exposure"),
            (cv2.CAP_PROP_AUTO_WB, 0.0, "auto white balance"),
            (cv2.CAP_PROP_AUTOFOCUS, 0.0, "autofocus"),
        ):
            try:
                capture.set(prop, value)
            except Exception as exc:
                print(f"[WARN] Failed to disable camera {name}: {exc}", flush=True)

        self._set_camera_property(capture, cv2.CAP_PROP_BRIGHTNESS, self.brightness, "brightness")
        if not self._v4l2_exposure_applied:
            self._set_camera_property(capture, cv2.CAP_PROP_EXPOSURE, self.exposure, "exposure")

    def _set_camera_property(self, capture, prop: int, value: float | None, name: str) -> None:
        if value is None:
            return
        try:
            applied = capture.set(prop, float(value))
            reported = float(capture.get(prop) or 0.0)
            if applied:
                print(f"[INFO] Camera {name} locked: requested={value:g}, reported={reported:g}", flush=True)
            else:
                print(
                    f"[WARN] Camera rejected {name} value: requested={value:g}, reported={reported:g}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[WARN] Failed to set camera {name}: {exc}", flush=True)

    def _write_task_metadata_yaml(self, task_name: str, capture) -> None:
        import cv2

        task_dir = self.output_dir / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        path = task_dir / TASK_METADATA_FILENAME

        lines: list[str] = [
            "# VR pose + video recording task metadata (auto-generated)",
            f"task_name: {_yaml_quote_string(task_name)}",
        ]
        if self.brightness is not None:
            lines.append(f"brightness: {self.brightness}")
        else:
            lines.append("brightness: null")
        if self.exposure is not None:
            lines.append(f"exposure: {self.exposure}")
        else:
            lines.append("exposure: null")
        lines.append('exposure_v4l2_control: "exposure_time_absolute"')
        lines.append(f"v4l2_manual_exposure_applied: {str(self._v4l2_exposure_applied).lower()}")
        if isinstance(self.source, str):
            lines.append(f"camera_source: {_yaml_quote_string(self.source)}")
        else:
            lines.append(f"camera_source: {int(self.source)}")

        if isinstance(self.source, int) and capture is not None:
            try:
                br = float(capture.get(cv2.CAP_PROP_BRIGHTNESS) or 0.0)
                ex = float(capture.get(cv2.CAP_PROP_EXPOSURE) or 0.0)
                lines.append(f"brightness_reported_opencv: {br}")
                lines.append(f"exposure_reported_opencv: {ex}")
            except Exception:
                pass

        try:
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"[INFO] Wrote {path}", flush=True)
        except OSError as exc:
            print(f"[WARN] Failed to write {path}: {exc}", flush=True)

    def build_writer(self, mp4_path: Path, frame_width: int, frame_height: int, fps: float):
        import cv2

        fourcc_text = "MJPG" if self.video_codec == "mjpg" else "mp4v"
        fourcc = cv2.VideoWriter_fourcc(*fourcc_text)
        writer = cv2.VideoWriter(str(mp4_path), fourcc, fps, (frame_width, frame_height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open video writer: {mp4_path}")
        return writer

    def _close_segment(self) -> None:
        if not self._recording_active:
            return

        if self._csv_writer is not None and self._csv_file is not None and self._csv_rows_buffer:
            self._csv_writer.writerows(self._csv_rows_buffer)
            self._csv_file.flush()
        if (
            self._video_ts_writer is not None
            and self._video_ts_file is not None
            and self._video_ts_rows_buffer
        ):
            self._video_ts_writer.writerows(self._video_ts_rows_buffer)
            self._video_ts_file.flush()

        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
        if self._video_ts_file is not None:
            self._video_ts_file.close()
            self._video_ts_file = None

        if self._current_segment_paths is not None:
            print(f"Saved CSV: {self._current_segment_paths['csv']}")
            print(f"Saved video timestamps CSV: {self._current_segment_paths['video_ts']}")
            print(f"Saved MP4: {self._current_segment_paths['mp4']}")
            if self._skipped_incomplete_frames > 0:
                print(
                    f"[INFO] Segment skipped {self._skipped_incomplete_frames} incomplete frames "
                    "(missing VR pose and/or Manus sample)"
                )

        self._csv_writer = None
        self._video_ts_writer = None
        self._csv_rows_buffer = []
        self._video_ts_rows_buffer = []
        self._current_segment_paths = None
        self._recording_active = False
        self._segment_target_frames = None
        self._next_auto_save_time = None
        self._segment_index += 1


def _v4l_device_info(index: int) -> dict[str, str]:
    """Read video device metadata without opening a camera."""
    try:
        output = subprocess.check_output(
            ["udevadm", "info", "--query=property", f"--name=/dev/video{index}"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, OSError):
        return {}
    return dict(line.split("=", 1) for line in output.splitlines() if "=" in line)


def _is_realsense(info: dict[str, str]) -> bool:
    return any("realsense" in info.get(key, "").lower() for key in ("ID_V4L_PRODUCT", "ID_MODEL"))


def usb_camera_indices() -> list[int]:
    """Exclude RealSense streams, metadata-only nodes and non-USB devices."""
    indices = []
    for device in Path("/dev").glob("video[0-9]*"):
        if not device.name[5:].isdigit():
            continue
        index = int(device.name[5:])
        info = _v4l_device_info(index)
        if info.get("ID_BUS") != "usb" or _is_realsense(info):
            continue
        if "capture" in info.get("ID_V4L_CAPABILITIES", "").split(":"):
            indices.append(index)
    return sorted(indices)


def resolve_video_source(value: str, *, realsense_enabled: bool) -> int | str:
    if value == "none":
        if not realsense_enabled:
            raise ValueError("Enable at least one camera.")
        return "none"
    if value == "auto":
        candidates = usb_camera_indices()
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            hint = " Use --source none for RealSense only." if realsense_enabled else ""
            raise ValueError("No separate USB camera detected. Connect one or specify --source N." + hint)
        raise ValueError(f"Multiple USB capture nodes {candidates}. Select the wrist camera with --source N.")

    # Accept an explicit index, a stable /dev/v4l/by-id link or a video file.
    try:
        index = int(value)
    except ValueError:
        match = re.fullmatch(r"/dev/video(\d+)", str(Path(value).resolve()))
        if not match:
            return value
        index = int(match.group(1))
    if realsense_enabled and _is_realsense(_v4l_device_info(index)):
        raise ValueError(
            f"--source {value} belongs to RealSense. Omit --source to select a separate USB camera "
            "or use --source none for RealSense only."
        )
    return index
