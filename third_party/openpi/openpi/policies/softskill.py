"""SoftSkill π0.5 configuration and inputs shared by training and inference."""

from openpi import transforms as T
from openpi.models import pi0_config, tokenizer
from openpi.policies import dexhand_gesture_dualcam_policy as dualcam

# Only the arm targets are relative to the measured state.
JOINT_MASK = T.make_bool_mask(6, -1)


def model_config(horizon):
    return pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
        action_horizon=horizon,
        discrete_state_input=False,
    )


def inputs(config, stats, tokenizer_path):
    return T.compose([
        dualcam.DexhandGestureDualcamInputs(model_type=config.model_type),
        T.DeltaActions(JOINT_MASK),
        T.Normalize(stats, use_quantiles=True),
        T.ResizeImages(224, 224),
        T.TokenizePrompt(tokenizer.PaligemmaTokenizer(tokenizer_path, config.max_token_len)),
        T.PadStatesAndActions(config.action_dim),
    ])
