"""SoftSkill RL-token training, adapted from the OpenPI RLT soft-hand model."""

import dataclasses

import flax.nnx as nnx
import flax.nnx.bridge as bridge
import jax
import jax.numpy as jnp
from openpi.models import gemma, model, pi0, pi0_config
from openpi.shared import nnx_utils

TOKEN_WEIGHTS = ("rlt_encoder", "rlt_decoder", "e_rl", "rl_out_proj")


@dataclasses.dataclass(frozen=True)
class RLTokenConfig(pi0_config.Pi0Config):
    pi05: bool = True
    discrete_state_input: bool = False
    paligemma_variant: str = "gemma_2b_lora"
    action_expert_variant: str = "gemma_300m_lora"
    decoder_context_dropout: float = 0.2

    def create(self, rng):
        return RLTokenModel(self, rngs=nnx.Rngs(rng))

    def get_freeze_filter(self):
        return nnx.Not(nnx_utils.PathRegex(f"({'|'.join(TOKEN_WEIGHTS)})(/.*)?"))


def token_transformer(config, dtype, rngs):
    # Inputs are continuous VLA features. A vocabulary table would add 526M unused weights.
    module = bridge.ToNNX(gemma.Module(configs=[config], embed_dtype=dtype, use_embedder=False))
    module.lazy_init(rngs=rngs, method="init", use_adarms=[False])
    return module


def masked_mse(prediction, target, mask):
    error = jnp.mean(jnp.square(prediction.astype(jnp.float32) - target.astype(jnp.float32)), axis=-1)
    return jnp.sum(jnp.where(mask, error, 0.0), axis=-1) / jnp.maximum(mask.sum(axis=-1), 1)


class RLTokenModel(pi0.Pi0):
    """Keep the SFT parameter paths intact so a checkpoint also contains its frozen VLA."""

    def __init__(self, config, rngs):
        super().__init__(config, rngs=rngs)
        self.decoder_context_dropout = config.decoder_context_dropout
        branch = gemma.Config(width=2048, depth=8, mlp_dim=8192, num_heads=8, num_kv_heads=1, head_dim=256)
        self.rlt_encoder = token_transformer(branch, config.dtype, rngs)
        self.rlt_decoder = token_transformer(branch, config.dtype, rngs)
        self.e_rl = nnx.Param(jax.random.normal(rngs.params(), (1, 1, branch.width)) * 0.02)
        self.rl_out_proj = nnx.Linear(branch.width, branch.width, rngs=rngs)

    def prefix_features(self, observation):
        # Prefix attention cannot see the action suffix. Skip the frozen action expert during training.
        tokens, mask, ar = self.embed_prefix(observation)
        (features, _), _, _ = self.PaliGemma.llm(
            [tokens, None], mask=pi0.make_attn_mask(mask, ar), positions=jnp.cumsum(mask, axis=1) - 1
        )
        return jax.lax.stop_gradient(features), mask

    def encode_rl_token(self, features, mask):
        batch = features.shape[0]
        query = jnp.broadcast_to(self.e_rl.value, (batch, 1, features.shape[-1])).astype(features.dtype)
        inputs = jnp.concatenate([jax.lax.stop_gradient(features), query], axis=1)
        valid = jnp.concatenate([mask, jnp.ones((batch, 1), dtype=bool)], axis=1)
        (encoded,), _, _ = self.rlt_encoder(
            [inputs], mask=valid[:, None, :] & valid[:, :, None], positions=jnp.cumsum(valid, axis=1) - 1
        )
        return encoded[:, -1].astype(jnp.float32)

    def observation_token(self, observation):
        """Frozen representation for stage training and policy queries, without augmentation."""
        observation = model.preprocess_observation(None, observation, train=False)
        return self.encode_rl_token(*self.prefix_features(observation))

    def reference(self, rng, observation, committed, delay):
        """One shared prefix pass for the RL token and the RTC-conditioned action expert."""
        obs = model.preprocess_observation(None, observation, train=False)
        inputs, mask, ar = self.embed_prefix(obs)
        (features, _), cache, _ = self.PaliGemma.llm(
            [inputs, None], mask=pi0.make_attn_mask(mask, ar), positions=jnp.cumsum(mask, axis=1) - 1
        )
        token = self.encode_rl_token(features, mask)
        batch, horizon, _ = committed.shape
        fixed = jnp.arange(horizon)[None, :] < delay[:, None]
        positions = mask.sum(axis=1, keepdims=True) + jnp.arange(horizon)[None, :]
        suffix_mask = jnp.concatenate([mask, jnp.ones((batch, horizon), bool)], axis=1)
        attention = jnp.broadcast_to(suffix_mask[:, None], (batch, horizon, suffix_mask.shape[1]))

        def denoise(i, x):
            t = jnp.where(fixed, 0.0, 1.0 - i * 0.1)
            x = jnp.where(fixed[..., None], committed, x)
            emb = pi0.posemb_sincos(t.reshape(-1), self.action_in_proj.out_features, 4e-3, 4.0)
            cond = nnx.swish(self.time_mlp_out(nnx.swish(self.time_mlp_in(emb))))
            (_, out), _, _ = self.PaliGemma.llm(
                [None, self.action_in_proj(x)],
                mask=attention,
                positions=positions,
                kv_cache=cache,
                adarms_cond=[None, cond.reshape(batch, horizon, -1)],
            )
            return x - 0.1 * self.action_out_proj(out)

        result = jax.lax.fori_loop(0, 10, denoise, jax.random.normal(rng, committed.shape))
        return token, jnp.where(fixed[..., None], committed, result)

    def decode_from_rl_token(self, rng, token, images, mask, *, train):
        # Teacher forcing: position i sees the token and preceding image features only.
        context = images[:, :-1]
        if train:
            keep = jax.random.bernoulli(rng, 1.0 - self.decoder_context_dropout, (*context.shape[:2], 1))
            context = context * keep
        inputs = jnp.concatenate([token[:, None].astype(images.dtype), context], axis=1)
        valid = jnp.concatenate([jnp.ones_like(mask[:, :1]), mask[:, :-1]], axis=1)
        causal = jnp.tril(jnp.ones((inputs.shape[1], inputs.shape[1]), dtype=bool))
        (decoded,), _, _ = self.rlt_decoder(
            [inputs],
            mask=causal & valid[:, None, :] & valid[:, :, None],
            positions=jnp.cumsum(valid, axis=1) - 1,
        )
        return self.rl_out_proj(decoded).astype(jnp.float32)

    def compute_loss(self, rng, observation, actions, *, train=False):
        del actions
        preprocess_rng, _, _, _, recon_rng = jax.random.split(rng, 5)
        observation = model.preprocess_observation(preprocess_rng, observation, train=train)
        features, valid = self.prefix_features(observation)
        token = self.encode_rl_token(features, valid)
        # Prompt features condition the encoder but are excluded from image reconstruction.
        prompt_length = (
            observation.tokenized_prompt.shape[1] if observation.tokenized_prompt is not None else 0
        )
        image_length = features.shape[1] - prompt_length
        images, mask = features[:, :image_length], valid[:, :image_length]
        prediction = self.decode_from_rl_token(recon_rng, token, images, mask, train=train)
        return masked_mse(prediction, images, mask)
