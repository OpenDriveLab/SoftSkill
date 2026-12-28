from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from .joint_fields import (
    OUTPUT_FIELDS,
    copy_soft_hand_fields,
    list_recording_csvs,
    reset_ik_warm_start,
    row_pose_valid,
    row_quaternion,
)
from .smoothing import (
    POSE_FIELDS,
    _apply_joints_to_rows,
    _apply_pose_to_rows,
    _read_csv_rows,
    _rows_to_joint_array,
    _rows_to_pose_arrays,
    _validate_window,
    _write_csv_rows,
    smooth_joint_array,
    smooth_pose_arrays,
)

DEFAULT_MAX_IK_ITER = 100000
DEFAULT_TOL_IK = 1e-8
DEFAULT_POS_THRESH = 0.03
DEFAULT_IK_ORI_THRESH = 0.3


@dataclass
class SmoothIkConfig:
    window: int = 9
    polyorder: int = 3
    pos_outlier_m: float = 0.05
    ori_outlier_deg: float = 20.0
    max_pos_step_m: float = 0.02
    joint_outlier_deg: float = 15.0
    max_joint_step_deg: float = 5.0
    max_ik_iter: int = DEFAULT_MAX_IK_ITER
    tol_ik: float = DEFAULT_TOL_IK
    pos_thresh: float = DEFAULT_POS_THRESH
    ik_ori_thresh: float = DEFAULT_IK_ORI_THRESH


@dataclass
class PipelineResult:
    pose_rows: int
    pose_outliers: int
    ik_failures: int
    joint_outliers: int
    joint_csv_path: Path


def create_arm_ik(config: SmoothIkConfig):
    from piper_ros_control.utils.ik_solver import Arm_IK

    return Arm_IK(
        max_ik_iter=config.max_ik_iter,
        tol_ik=config.tol_ik,
        pos_thresh=config.pos_thresh,
        ori_thresh=config.ik_ori_thresh,
    )


def _convert_smoothed_rows_to_joint_rows(
    arm_ik,
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], int]:
    reset_ik_warm_start(arm_ik)
    output_rows: list[dict[str, str]] = []
    fail_count = 0
    last_joints = [0.0] * 6

    for row in rows:
        if not row_pose_valid(row):
            raise ValueError("Missing pose or timestamp would break frame alignment")

        x = float(row["x"])
        y = float(row["y"])
        z = float(row["z"])
        qx, qy, qz, qw = row_quaternion(row)
        sol_q, _, ok = arm_ik.get_ik_solution_quat(x, y, z, qx, qy, qz, qw)

        if ok and sol_q is not None:
            last_joints = [float(sol_q[index]) for index in range(6)]
        else:
            fail_count += 1

        gripper_text = (row.get("gripper") or "").strip()
        gripper_value = gripper_text if gripper_text else "0.000000"
        out_row = {
            "timestamp_unix_s": f"{float(row['timestamp_unix_s']):.6f}",
            "joint1": f"{last_joints[0]:.6f}",
            "joint2": f"{last_joints[1]:.6f}",
            "joint3": f"{last_joints[2]:.6f}",
            "joint4": f"{last_joints[3]:.6f}",
            "joint5": f"{last_joints[4]:.6f}",
            "joint6": f"{last_joints[5]:.6f}",
            "gripper": gripper_value,
        }
        out_row.update(copy_soft_hand_fields(row))
        output_rows.append(out_row)

    if not output_rows:
        raise RuntimeError("No valid pose rows for IK conversion")
    return output_rows, fail_count


def process_pose_csv_to_smooth_joint(
    pose_csv_path: Path,
    joint_csv_path: Path,
    arm_ik,
    config: SmoothIkConfig,
) -> PipelineResult:
    """Smooth pose, convert to joints via IK, smooth joints; write joint CSV."""
    window = _validate_window(config.window, config.polyorder)
    fieldnames, rows = _read_csv_rows(pose_csv_path)
    missing_pose = [field for field in POSE_FIELDS if field not in fieldnames]
    if missing_pose:
        raise RuntimeError(f"{pose_csv_path.name} missing pose columns: {missing_pose}")

    xyz, rpy_deg = _rows_to_pose_arrays(rows)
    xyz_smooth, rpy_smooth, pose_outliers = smooth_pose_arrays(
        xyz,
        rpy_deg,
        window=window,
        polyorder=config.polyorder,
        pos_outlier_m=config.pos_outlier_m,
        ori_outlier_deg=config.ori_outlier_deg,
        max_pos_step_m=config.max_pos_step_m,
    )
    _apply_pose_to_rows(rows, xyz_smooth, rpy_smooth)

    joint_rows, ik_failures = _convert_smoothed_rows_to_joint_rows(arm_ik, rows)
    joints = _rows_to_joint_array(joint_rows)
    joints_smooth, joint_outliers = smooth_joint_array(
        joints,
        window=window,
        polyorder=config.polyorder,
        joint_outlier_deg=config.joint_outlier_deg,
        max_joint_step_deg=config.max_joint_step_deg,
    )
    _apply_joints_to_rows(joint_rows, joints_smooth)

    joint_csv_path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv_rows(joint_csv_path, OUTPUT_FIELDS, joint_rows)

    return PipelineResult(
        pose_rows=len(rows),
        pose_outliers=pose_outliers,
        ik_failures=ik_failures,
        joint_outliers=joint_outliers,
        joint_csv_path=joint_csv_path,
    )


def joint_output_path(pose_csv_path: Path) -> Path:
    return pose_csv_path.with_name(f"{pose_csv_path.stem}_joint.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Batch convert recording_XXX.csv to recording_XXX_joint.csv "
            "using the collect-time pipeline: smooth pose -> IK -> smooth joint."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Folder containing recording_XXX.csv files.",
    )
    parser.add_argument(
        "--segment",
        type=int,
        default=0,
        help="Convert only recording_XXX.csv for this segment index (0 = all).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing recording_XXX_joint.csv files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    try:
        csv_paths = list_recording_csvs(dataset_dir)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", flush=True)
        return 1

    if args.segment > 0:
        segment_path = dataset_dir / f"recording_{args.segment:03d}.csv"
        if not segment_path.is_file():
            print(f"[ERROR] Segment CSV not found: {segment_path}", flush=True)
            return 1
        csv_paths = [segment_path]

    if not csv_paths:
        print(f"[ERROR] No recording_XXX.csv files in {dataset_dir}", flush=True)
        return 1

    config = SmoothIkConfig()
    print(
        "[INFO] Pipeline: smooth pose -> offline IK -> smooth joint "
        f"(window={config.window}, polyorder={config.polyorder})",
        flush=True,
    )
    print(
        "[INFO] IK params: "
        f"max_iter={config.max_ik_iter}, tol={config.tol_ik}, "
        f"pos_thresh={config.pos_thresh}, ori_thresh={config.ik_ori_thresh}",
        flush=True,
    )
    print(f"[INFO] Converting {len(csv_paths)} CSV file(s) in {dataset_dir}", flush=True)

    arm_ik = create_arm_ik(config)
    failed = 0
    converted = 0
    total_ik_failures = 0
    total_rows = 0

    for idx, pose_csv in enumerate(csv_paths, start=1):
        joint_csv = joint_output_path(pose_csv)
        if joint_csv.is_file() and not args.overwrite:
            print(f"[{idx}/{len(csv_paths)}] skip existing {joint_csv.name}", flush=True)
            continue

        print(
            f"[{idx}/{len(csv_paths)}] {pose_csv.name} -> {joint_csv.name} ...",
            flush=True,
        )
        try:
            result = process_pose_csv_to_smooth_joint(pose_csv, joint_csv, arm_ik, config)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[ERROR] {pose_csv.name}: {exc}", flush=True)
            continue

        converted += 1
        total_ik_failures += result.ik_failures
        total_rows += result.pose_rows
        print(
            f"[PIPELINE] rows={result.pose_rows}, pose_outliers={result.pose_outliers}, "
            f"ik_failures={result.ik_failures}, joint_outliers={result.joint_outliers} -> "
            f"{result.joint_csv_path.name}",
            flush=True,
        )

    print(
        f"[SUMMARY] converted={converted}/{len(csv_paths)}, ik_failures={total_ik_failures}/{total_rows}",
        flush=True,
    )
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
