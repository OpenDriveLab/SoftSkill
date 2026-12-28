import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model
from openpi.policies import dexhand_gesture_common as _common

GestureActionMode = _common.GestureActionMode
JOINT_DIM = _common.JOINT_DIM
GESTURE_DIM = _common.GESTURE_DIM
STATE_DIM = _common.STATE_DIM
ACTION_DIM = _common.STATE_DIM
action_dim = _common.action_dim
effective_repo_id = _common.effective_repo_id
norm_stats_asset_id = _common.norm_stats_asset_id

ROBOT_TYPE_BASE = "dexhand_gesture_dualcam"


def robot_type_for_mode(mode: GestureActionMode = GestureActionMode.gesture_continuous) -> str:
    return _common.robot_type_for_mode(mode, base=ROBOT_TYPE_BASE)


def make_dexhand_gesture_dualcam_example(
    mode: GestureActionMode = GestureActionMode.gesture_continuous,
) -> dict:
    """Creates a random input example for the dual-camera gesture dexhand policy."""
    del mode
    return {
        "observation/state": np.random.rand(STATE_DIM),
        "observation/front_image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "prompt": "Grab the object and place it into the basket",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class DexhandGestureDualcamInputs(transforms.DataTransformFn):
    """Inputs for a 6-DoF arm with one scalar gesture and front + wrist cameras."""

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        front_image = _parse_image(data["observation/front_image"])
        wrist_image = _parse_image(data["observation/wrist_image"])
        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": front_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(front_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.False_,
            },
        }

        if "actions" in data:
            inputs["actions"] = data["actions"]
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class DexhandGestureDualcamOutputs(transforms.DataTransformFn):
    """Outputs for the dual-camera gesture dexhand policy."""

    gesture_action_mode: GestureActionMode = GestureActionMode.gesture_continuous

    def __call__(self, data: dict) -> dict:
        dim = action_dim(self.gesture_action_mode)
        return {"actions": np.asarray(data["actions"][:, :dim])}
