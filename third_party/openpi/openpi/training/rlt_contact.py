"""Load and validate stage-2 contact settings once, outside the training JIT."""

import json
from pathlib import Path

import numpy as np


def load_settings(path, *, chunk_size, gain, limit):
    document = json.loads(Path(path).read_text())
    if document["version"] != 1 or document["segment"] != 2:
        raise ValueError("contact refinement settings must be version 1, segment 2")
    if document["chunk_size"] != chunk_size or not np.isclose(document["gain"], gain):
        raise ValueError("stage-2 chunk size/gain must match its contact-refinement checkpoint")
    if document["limit"] != limit:
        raise ValueError("stage-2 action bound must match its contact-refinement checkpoint")
    steps = int(document["prefix_steps"])
    if not 0 <= steps < chunk_size or gain <= 0 or limit is None or limit <= 0:
        raise ValueError("invalid contact prefix, gain or bound")
    settings = {k: np.asarray(document[k], np.float32) for k in (
        "gain", "limit", "human_weight", "xyz_weight", "rotation_weight", "bc_multiplier", "online_update_scale",
        "recent_fraction",
    )}
    settings["mask"] = (np.arange(chunk_size)[None, :, None] >= steps).astype(np.float32)
    geometry = {k: np.asarray(v, np.float32) for k, v in document["geometry"].items()}
    shapes = {"action_lo": (6,), "action_scale": (6,), "state_lo": (6,), "state_scale": (6,),
              "axes": (6, 3), "origins": (6, 4, 4)}
    if any(geometry[k].shape != shape or not np.isfinite(geometry[k]).all() for k, shape in shapes.items()):
        raise ValueError("invalid contact normalization/URDF geometry")
    if any(not np.isfinite(settings[k]) or settings[k] < 0 for k in (
        "human_weight", "xyz_weight", "rotation_weight", "bc_multiplier", "online_update_scale",
    )):
        raise ValueError("invalid contact loss weights")
    if not 0 < settings["online_update_scale"] <= 1:
        raise ValueError("online actor update scale must be in (0, 1]")
    settings["geometry"] = geometry
    settings["xyz_axis_weights"] = np.asarray(document["xyz_axis_weights"], np.float32)
    if settings["xyz_axis_weights"].shape != (3,) or not (settings["xyz_axis_weights"] > 0).all():
        raise ValueError("contact XYZ axis weights must be positive")
    if not 0 <= settings["recent_fraction"] <= 1:
        raise ValueError("recent replay fraction must be in [0, 1]")
    settings["prefix_value"] = np.asarray(document["prefix_value"], np.float32)
    if settings["prefix_value"].shape != (32,) or not np.isfinite(settings["prefix_value"]).all():
        raise ValueError("contact prefix must be a finite 32-dimensional current-pose hold")
    return settings
