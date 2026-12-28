"""Temporal stage predictor adapted from the OpenPI RLT handover head."""

from dataclasses import dataclass

import flax.nnx as nnx
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class StageConfig:
    stage_count: int
    window: int = 16
    stride: int = 10
    jitter: int = 5
    width: int = 256
    dropout: float = 0.1
    token_dim: int = 2048
    state_dim: int = 32

    @property
    def classes(self):
        return 2 * self.stage_count + 1


class StagePredictor(nnx.Module):
    def __init__(self, config, rngs):
        self.config = config
        d = config.width
        self.slot_proj = nnx.Linear(config.token_dim + config.state_dim, d, rngs=rngs)
        self.state_proj = nnx.Linear(config.state_dim, d, rngs=rngs)
        self.layers = [nnx.Linear((config.window + 1) * d, d, rngs=rngs), nnx.Linear(d, d, rngs=rngs)]
        self.out = nnx.Linear(d, config.classes, rngs=rngs)
        self.dropout = nnx.Dropout(config.dropout, deterministic=True)

    def __call__(self, z_window, state_window, state, *, rngs=None):
        # The commanded gesture can depend on the accepted stage. Exclude it from both inputs.
        slots = self.slot_proj(jnp.concatenate([z_window, state_window.at[..., 6].set(0)], axis=-1))
        current = self.state_proj(state.at[..., 6].set(0))
        x = jnp.concatenate([slots.reshape(slots.shape[0], -1), current], axis=-1)
        for layer in self.layers:
            x = self.dropout(nnx.swish(layer(x)), rngs=rngs)
        return self.out(x)

    def loss(self, rng, inputs, targets):
        logits = self(*inputs, rngs=nnx.Rngs(dropout=rng))
        return -jnp.mean(jnp.sum(targets * jax.nn.log_softmax(logits), axis=-1))
