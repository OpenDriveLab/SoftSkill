"""Read online learning settings from the same task used by the recorder and clients."""

import math

from data_collection.core.config import read_task


def online_settings(task):
    data = read_task(task)
    count = len(data["stages"])
    settings = data.get("rl", {})
    if not isinstance(settings, dict):
        raise ValueError(f"{task}: rl must be an object")

    # New tasks start with the grasping recipe and one actor per prompt.
    defaults = dict(
        learning_starts=300,
        actor_starts=0,
        critic_warmup=2000,
        batch_size=512,
        actor_std=1e-6,
        intervention_bc_weight=1.0,
        reference_dropout=0.5,
        residual_smoothness_weight=0.0,
        max_action_delta=0.04,
        actor_residual_ema=0.8,
        actor_delta_scale=1.0,
        publish_interval=50,
        save_interval=5000,
        wait_for_publish=False,
    )
    if unknown := settings.keys() - defaults.keys():
        raise ValueError(f"{task}: unknown rl settings {sorted(unknown)}")
    values = defaults | settings
    starts = values.pop("actor_starts")
    if type(starts) is int:
        starts = [starts] * count
    if (
        not isinstance(starts, list)
        or len(starts) != count
        or any(type(n) is not int or n < 0 for n in starts)
    ):
        raise ValueError(f"{task}: rl.actor_starts needs a nonnegative integer or one per stage ({count})")
    for key, value in values.items():
        if type(defaults[key]) is int:
            valid = type(value) is int and value >= (0 if key == "critic_warmup" else 1)
        elif type(defaults[key]) is bool:
            valid = type(value) is bool
        else:
            valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
            if key in ("actor_residual_ema", "reference_dropout"):
                valid = valid and value <= 1
        if not valid:
            raise ValueError(f"{task}: invalid rl.{key} value {value!r}")
    return tuple(starts), values
