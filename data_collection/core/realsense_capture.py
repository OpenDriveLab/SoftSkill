"""Intel RealSense RGB + Z16 depth capture for dataset recording."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

try:
    import pyrealsense2 as rs
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise ImportError(
        "pyrealsense2 is required for RealSense capture. "
        "Install it in the active conda env, e.g. `pip install pyrealsense2`."
    ) from exc


@dataclass(frozen=True)
class RealsenseIntrinsics:
    serial_number: str
    model: str
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float
    depth_scale: float


@dataclass(frozen=True)
class RealsenseSample:
    color: np.ndarray
    depth: np.ndarray
    host_unix_s: float
    color_device_ms: float
    depth_device_ms: float


class RealsenseCapture:
    """Capture aligned RealSense color (BGR8) and depth (uint16, millimeters)."""

    def __init__(
        self,
        *,
        serial_number: str = "",
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
    ) -> None:
        self.serial_number = serial_number.strip()
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._pipeline: rs.pipeline | None = None
        self._align: rs.align | None = None
        self._depth_scale: float = 0.001
        self._intrinsics: RealsenseIntrinsics | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._pipeline is not None:
            return

        config = rs.config()
        if self.serial_number:
            config.enable_device(self.serial_number)

        fps = max(1, int(round(self.fps)))
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, fps)

        pipeline = rs.pipeline()
        profile = pipeline.start(config)
        self._align = rs.align(rs.stream.color)
        depth_sensor = profile.get_device().first_depth_sensor()
        self._depth_scale = float(depth_sensor.get_depth_scale())

        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        color_intrinsics = color_stream.get_intrinsics()
        device = profile.get_device()
        self._intrinsics = RealsenseIntrinsics(
            serial_number=device.get_info(rs.camera_info.serial_number),
            model=device.get_info(rs.camera_info.name),
            width=color_intrinsics.width,
            height=color_intrinsics.height,
            fx=color_intrinsics.fx,
            fy=color_intrinsics.fy,
            ppx=color_intrinsics.ppx,
            ppy=color_intrinsics.ppy,
            depth_scale=self._depth_scale,
        )

        # Warm up a few frames so the first recorder read is stable.
        for _ in range(30):
            try:
                pipeline.wait_for_frames(timeout_ms=3000)
            except RuntimeError:
                break

        self._pipeline = pipeline

    def stop(self) -> None:
        with self._lock:
            if self._pipeline is not None:
                try:
                    self._pipeline.stop()
                except Exception:
                    pass
                self._pipeline = None
            self._align = None

    def read(self) -> RealsenseSample | None:
        with self._lock:
            if self._pipeline is None or self._align is None:
                return None
            try:
                frames = self._pipeline.wait_for_frames(timeout_ms=1000)
            except RuntimeError:
                return None

            aligned = self._align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                return None

            color = np.asanyarray(color_frame.get_data())
            depth = np.asanyarray(depth_frame.get_data())
            if color.size == 0 or depth.size == 0:
                return None
            host_unix_s = time.time()
            return RealsenseSample(
                color=color,
                depth=depth,
                host_unix_s=host_unix_s,
                color_device_ms=float(color_frame.get_timestamp()),
                depth_device_ms=float(depth_frame.get_timestamp()),
            )

    def read_legacy(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        sample = self.read()
        if sample is None:
            return None, None
        return sample.color, sample.depth

    def get_intrinsics(self) -> RealsenseIntrinsics | None:
        return self._intrinsics


def depth_to_visual_bgr(depth_z16: np.ndarray) -> np.ndarray:
    """Convert uint16 depth (mm) to a BGR preview image."""
    import cv2

    if depth_z16 is None or depth_z16.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)

    depth = depth_z16.astype(np.float32)
    valid = depth > 0
    if not np.any(valid):
        return np.zeros((*depth_z16.shape, 3), dtype=np.uint8)

    near = float(np.percentile(depth[valid], 5))
    far = float(np.percentile(depth[valid], 95))
    if far <= near:
        far = near + 1.0

    clipped = np.clip(depth, near, far)
    normalized = ((clipped - near) / (far - near) * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    colored[~valid] = 0
    return colored
