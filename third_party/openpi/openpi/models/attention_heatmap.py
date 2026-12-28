"""JAX utilities for aggregating LLM attention into per-camera patch heatmaps."""

from __future__ import annotations

import jax.numpy as jnp

# SigLIP So400m/14 on 224x224 inputs yields 16x16 = 256 patch tokens per image.
TOKENS_PER_IMAGE = 256
PATCHES_PER_SIDE = 16

# Image key order used by Pi0/Pi0.5 preprocessing.
IMAGE_KEY_ORDER = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)


def _extract_camera_heatmap(
    action_attn: jnp.ndarray,
    *,
    start: int,
    end: int,
    enabled: jnp.ndarray,
    patches_per_side: int,
) -> jnp.ndarray:
    patch_attn = action_attn[start:end]
    patch_grid = patch_attn.reshape(patches_per_side, patches_per_side)
    return jnp.where(enabled, patch_grid, jnp.zeros_like(patch_grid))


def aggregate_dual_camera_heatmaps(
    attn_weights: jnp.ndarray,
    img_masks: jnp.ndarray,
    *,
    action_horizon: int,
    tokens_per_image: int = TOKENS_PER_IMAGE,
    patches_per_side: int = PATCHES_PER_SIDE,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Aggregate action->image attention into front/wrist 16x16 heatmaps.

    Args:
        attn_weights: Array shaped ``(batch, heads, query_len, key_len)``.
        img_masks: bool array shaped ``(num_images,)`` for ``IMAGE_KEY_ORDER``.
        action_horizon: Number of trailing suffix tokens treated as action queries.

    Returns:
        Tuple of ``(front_heatmap, wrist_heatmap)`` arrays with shape
        ``(patches_per_side, patches_per_side)``. Values are mean raw softmax
        attention weights (typically small, not min-max normalized).
    """
    attn = attn_weights[0].astype(jnp.float32)
    action_attn = attn[:, -action_horizon:, :]
    action_attn = jnp.mean(action_attn, axis=(0, 1))

    front_start = 0
    front_end = tokens_per_image
    wrist_start = tokens_per_image
    wrist_end = 2 * tokens_per_image

    front_enabled = img_masks[0]
    wrist_enabled = img_masks[1]

    front = _extract_camera_heatmap(
        action_attn,
        start=front_start,
        end=front_end,
        enabled=front_enabled,
        patches_per_side=patches_per_side,
    )
    wrist = _extract_camera_heatmap(
        action_attn,
        start=wrist_start,
        end=wrist_end,
        enabled=wrist_enabled,
        patches_per_side=patches_per_side,
    )
    return front, wrist
