"""Per-source acquisition timestamps for multi-sensor dataset recording."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields


def format_unix_timestamp(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{float(value):.6f}"


def format_device_ms(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{float(value):.6f}"


def compute_sync_span_ms(bundle: SampleSourceTimestamps) -> float | None:
    host_values = [
        bundle.usb_video_host_unix_s,
        bundle.realsense_rgb_host_unix_s,
        bundle.realsense_depth_host_unix_s,
        bundle.vr_host_recv_unix_s,
        bundle.manus_host_recv_unix_s,
        bundle.arm_host_unix_s,
    ]
    present = [value for value in host_values if value is not None and math.isfinite(value)]
    if len(present) < 2:
        return None
    return (max(present) - min(present)) * 1000.0


@dataclass
class SampleSourceTimestamps:
    """Host/device timestamps captured as each modality is read."""

    usb_video_host_unix_s: float | None = None
    realsense_rgb_host_unix_s: float | None = None
    realsense_depth_host_unix_s: float | None = None
    realsense_rgb_device_ms: float | None = None
    realsense_depth_device_ms: float | None = None
    vr_host_recv_unix_s: float | None = None
    manus_host_recv_unix_s: float | None = None
    arm_host_unix_s: float | None = None

    def to_csv_fields(self) -> dict[str, str]:
        row = {
            "usb_video_host_unix_s": format_unix_timestamp(self.usb_video_host_unix_s),
            "realsense_rgb_host_unix_s": format_unix_timestamp(self.realsense_rgb_host_unix_s),
            "realsense_depth_host_unix_s": format_unix_timestamp(self.realsense_depth_host_unix_s),
            "realsense_rgb_device_ms": format_device_ms(self.realsense_rgb_device_ms),
            "realsense_depth_device_ms": format_device_ms(self.realsense_depth_device_ms),
            "vr_host_recv_unix_s": format_unix_timestamp(self.vr_host_recv_unix_s),
            "manus_host_recv_unix_s": format_unix_timestamp(self.manus_host_recv_unix_s),
            "arm_host_unix_s": format_unix_timestamp(self.arm_host_unix_s),
        }
        span_ms = compute_sync_span_ms(self)
        row["sync_span_ms"] = "" if span_ms is None else f"{span_ms:.3f}"
        return row

    def with_held_fields(
        self,
        *,
        vr_held: bool,
        manus_held: bool,
        fallback: SampleSourceTimestamps,
    ) -> SampleSourceTimestamps:
        data = {field.name: getattr(self, field.name) for field in fields(self)}
        if vr_held:
            data["vr_host_recv_unix_s"] = fallback.vr_host_recv_unix_s
        if manus_held:
            data["manus_host_recv_unix_s"] = fallback.manus_host_recv_unix_s
        return SampleSourceTimestamps(**data)


SOURCE_TIMESTAMP_CSV_FIELDS = [
    "usb_video_host_unix_s",
    "realsense_rgb_host_unix_s",
    "realsense_depth_host_unix_s",
    "realsense_rgb_device_ms",
    "realsense_depth_device_ms",
    "vr_host_recv_unix_s",
    "manus_host_recv_unix_s",
    "arm_host_unix_s",
    "sync_span_ms",
]
