# Adapted from the SoftSkill OpenPI RLT fork. See THIRD_PARTY.md.
"""RLT Stage B: train the actor and twin critics on cached RL tokens.

Everything the VLA contributes -- the RL token `z_rl` and the reference chunk `a_ref` -- comes from
the Stage A.5 cache, so this loop touches only small MLPs and runs at thousands of steps/second.

Two things make the update non-standard and are worth reading carefully:

1. The actor loss reads Q_psi. A single combined gradient would therefore push the critic to inflate
   its own values. The two objectives are differentiated separately under complementary parameter
   filters, so critic gradients come only from L_Q and actor gradients only from L_pi.
2. Critic Q warmup. `actor_gate` zeroes the actor gradient until the critic has been trained for
   `critic_warmup_steps`, and thereafter only lets it through every
   `critic_updates_per_actor_update` steps (Appendix B: 2 critic updates per actor update). Target
   critics are soft-updated on every step the critic moves.

"""

import dataclasses
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import optax
from openpi.models import rlt_actor_critic


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    model: rlt_actor_critic.RLTActorCriticConfig
    lr_schedule: _optimizer.LRScheduleConfig
    batch_size: int = 512
    critic_warmup_steps: int = 2000
    critic_updates_per_actor_update: int = 2
    optimizer: _optimizer.AdamW = _optimizer.AdamW()


# The two objectives own disjoint parameter subtrees. Target critics are updated by Polyak
# averaging, never by the optimizer, so they are excluded from both.
_CRITIC_FILTER = nnx.All(nnx.Param, nnx_utils.PathRegex(r"critic_\d.*"))
_ACTOR_FILTER = nnx.All(nnx.Param, nnx_utils.PathRegex(r"actor.*"))
_TRAINABLE_FILTER = nnx.Any(_CRITIC_FILTER, _ACTOR_FILTER)


@at.typecheck
def init_train_state(
    config: TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng: at.KeyArrayLike) -> training_utils.TrainState:
        model = config.model.create(rng)
        params = nnx.state(model)
        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            # Separate optimizer state per objective. The same `tx` drives both -- AdamW does not
            # care which subtree it is applied to -- but the moments must not be shared, because the
            # actor is updated on only a subset of the steps the critic is.
            opt_state=(tx.init(params.filter(_CRITIC_FILTER)), tx.init(params.filter(_ACTOR_FILTER))),
            ema_decay=None,
            ema_params=None,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=False)
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    train_state = jax.jit(init, in_shardings=replicated_sharding, out_shardings=state_sharding)(init_rng)
    return train_state, state_sharding


@at.typecheck
def train_step(
    config: TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: dict[str, at.Array],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    critic_rng, actor_rng = jax.random.split(jax.random.fold_in(rng, state.step))

    def critic_loss_fn(model, rng):
        return model.critic_loss(rng, batch)

    def actor_loss_fn(model, rng):
        return model.actor_loss(rng, batch)

    critic_grads, critic_info = nnx.grad(critic_loss_fn, argnums=nnx.DiffState(0, _CRITIC_FILTER), has_aux=True)(
        model, critic_rng
    )
    actor_grads, actor_info = nnx.grad(actor_loss_fn, argnums=nnx.DiffState(0, _ACTOR_FILTER), has_aux=True)(
        model, actor_rng
    )

    # Critic Q warmup, then 2 critic updates per actor update.
    open_gate = jnp.logical_and(
        state.step >= config.critic_warmup_steps,
        state.step % config.critic_updates_per_actor_update == 0,
    )

    critic_params = state.params.filter(_CRITIC_FILTER)
    actor_params = state.params.filter(_ACTOR_FILTER)
    critic_opt_state, actor_opt_state = state.opt_state

    critic_updates, new_critic_opt_state = state.tx.update(critic_grads, critic_opt_state, critic_params)
    actor_updates, new_actor_opt_state = state.tx.update(actor_grads, actor_opt_state, actor_params)

    # A closed gate must be a genuine no-op. Zeroing only the gradient is not enough: Adam's stored
    # moments would keep nudging the actor on the suppressed steps, so the warmup would leak and the
    # 2:1 ratio would not hold. Roll the actor's optimizer state back as well.
    actor_updates = jax.tree.map(lambda u: u * open_gate.astype(u.dtype), actor_updates)
    if "contact_settings" in batch:
        # This batch key is only supplied to the second stage. Keep the first
        # and third stage's optimizer, learning rate and update gates intact.
        actor_updates = jax.tree.map(lambda u: u * batch["contact_settings"]["online_update_scale"], actor_updates)
    new_actor_opt_state = jax.tree.map(
        lambda new, old: jnp.where(open_gate, new, old), new_actor_opt_state, actor_opt_state
    )

    new_params = nnx.State.merge(
        optax.apply_updates(critic_params, critic_updates),
        optax.apply_updates(actor_params, actor_updates),
    )
    new_opt_state = (new_critic_opt_state, new_actor_opt_state)

    nnx.update(model, new_params)
    # psi' <- tau * psi + (1 - tau) * psi'. The critic moves every step, so the targets do too.
    rlt_actor_critic.soft_update_targets(model, config.model.target_tau)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    info = {
        **critic_info,
        **actor_info,
        "actor_gate": open_gate.astype(jnp.float32),
        "critic_grad_norm": optax.global_norm(critic_grads),
        "actor_grad_norm": optax.global_norm(actor_grads),
    }
    return new_state, info
