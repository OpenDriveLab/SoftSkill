"""Shared gesture action-mode helpers for single- and dual-camera dexhand pipelines."""

from __future__ import annotations

import enum

JOINT_DIM = 6
GESTURE_DIM = 1
STATE_DIM = JOINT_DIM + GESTURE_DIM


class GestureActionMode(enum.StrEnum):
    """How gesture is represented during training and inference.

    gesture_continuous:
        7D action = 6 arm joints + 1 gesture scalar.
    gesture_classify:
        6D action = arm joints only; gesture stays in 7D state as context.
    """

    gesture_continuous = "gesture_continuous"
    gesture_classify = "gesture_classify"


def action_dim(mode: GestureActionMode = GestureActionMode.gesture_continuous) -> int:
    if mode == GestureActionMode.gesture_classify:
        return JOINT_DIM
    return STATE_DIM


def effective_repo_id(repo_id: str, mode: GestureActionMode = GestureActionMode.gesture_continuous) -> str:
    """LeRobot dataset id and norm-stats key for the given gesture mode.

    Appends ``__<mode>`` to the base repo id, e.g.
    ``dexhand/foo`` + ``gesture_classify`` -> ``dexhand/foo__gesture_classify``.
    """
    suffix = f"__{mode.value}"
    if repo_id.endswith(suffix):
        return repo_id
    return f"{repo_id}{suffix}"


def norm_stats_asset_id(repo_id: str, mode: GestureActionMode = GestureActionMode.gesture_continuous) -> str:
    return effective_repo_id(repo_id, mode)


def robot_type_for_mode(mode: GestureActionMode, *, base: str) -> str:
    if mode == GestureActionMode.gesture_continuous:
        return base
    return f"{base}_{mode.value}"
