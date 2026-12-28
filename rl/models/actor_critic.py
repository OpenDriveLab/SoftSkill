"""Original OpenPI RLT inference functions and soft-hand experiment configurations."""

import dataclasses
import sys
from pathlib import Path

import flax.nnx as nnx
import jax

from rl.inputs import ROOT
from rl.tasks import online_settings

sys.path.insert(0, str(ROOT / "third_party/openpi"))
from openpi.models import rlt_actor_critic
from openpi.training import optimizer, train_rlt_ac


def _actor_functions(model: rlt_actor_critic.RLTActorCritic):
    """Jitted actor/critic applies that take the params as an argument.

    `nnx_utils.module_jit` freezes module state, which is right for the frozen VLA and wrong here:
    the learner thread republishes actor parameters every few dozen steps. Threading `params`
    through as an ordinary pytree argument instead means a publish is a single atomic attribute
    swap, with no lock on the inference path.
    """
    graphdef = nnx.graphdef(model)

    @jax.jit
    def sample(params, rng, z, state, a_ref):
        return nnx.merge(graphdef, params).sample(rng, z, state, a_ref)[0]

    @jax.jit
    def mean(params, z, state, a_ref):
        return nnx.merge(graphdef, params).deterministic_action(z, state, a_ref)

    @jax.jit
    def q_value(params, z, state, chunk):
        return nnx.merge(graphdef, params)._q_min(z, state, chunk, target=False)  # noqa: SLF001

    return sample, mean, q_value


def offline_config(batch_size=512, warmup=2000):
    """The rlt_pi05_ac_softhand preset in config_rlt_ac.py."""
    return train_rlt_ac.TrainConfig(
        model=rlt_actor_critic.RLTActorCriticConfig(gamma=0.995, actor_reference_dims=6, action_edit_dims=6),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=1000, peak_lr=2e-4, decay_steps=20000, decay_lr=1e-5
        ),
        batch_size=batch_size,
        critic_warmup_steps=warmup,
    )


@dataclasses.dataclass(frozen=True)
class OnlineConfig:
    checkpoint_dir: Path
    max_critical_segments: int
    ac: train_rlt_ac.TrainConfig
    learning_starts: int
    segment_warmup_transitions: tuple[int, ...]
    max_action_delta: float
    actor_residual_ema: float
    actor_delta_scale: float
    publish_interval: int
    save_interval: int
    wait_for_publish: bool
    updates_per_env_step: float = 5.0
    seed: int = 42
    chunk_size: int = 16
    frozen_segments: tuple = ()
    ac_params_paths: tuple = ()
    ac_params_path: str | None = None

    @property
    def buffer_dir(self):
        return self.checkpoint_dir / "buffer"


def online_config(task, path):
    thresholds, options = online_settings(task)
    model = dataclasses.replace(
        offline_config().model,
        noise_knots=4,
        noise_taper_steps=6,
        actor_std=options.pop("actor_std"),
        intervention_bc_weight=options.pop("intervention_bc_weight"),
        reference_dropout=options.pop("reference_dropout"),
        residual_smoothness_weight=options.pop("residual_smoothness_weight"),
    )
    ac = train_rlt_ac.TrainConfig(
        model=model,
        lr_schedule=optimizer.ConstantSchedule(lr=1e-4),
        batch_size=options.pop("batch_size"),
        critic_warmup_steps=options.pop("critic_warmup"),
    )
    return OnlineConfig(path, len(thresholds), ac, segment_warmup_transitions=thresholds, **options)
