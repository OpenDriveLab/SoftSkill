"""Adapted from the OpenPI JAX trainer for the SoftSkill LoRA policy."""

import dataclasses
import functools
import json
from typing import Any

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders
import optax
from flax.training import common_utils
from openpi.models import pi0_config
from openpi.policies import softskill
from tqdm import tqdm

from training.loader import batches


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    model: pi0_config.Pi0Config
    weight_loader: _weight_loaders.WeightLoader
    optimizer: _optimizer.OptimizerConfig = _optimizer.AdamW()
    lr_schedule: _optimizer.CosineDecaySchedule = _optimizer.CosineDecaySchedule()
    ema_decay: None = None

    @property
    def freeze_filter(self):
        return self.model.get_freeze_filter()

    @property
    def trainable_filter(self):
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {
            k: v
            for k, v in traverse_util.flatten_dict(loaded_params).items()
            if not isinstance(v, jax.ShapeDtypeStruct)
        }
    )


@at.typecheck
def init_train_state(
    config: TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, *, resume: bool
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(
            params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16))
        )

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


@at.typecheck
def train_step(
    config: TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
    ):
        chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        return jnp.mean(chunked_loss)

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    loss, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(model, train_rng, observation, actions)

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
    }
    return new_state, info


def train(args, samples, stats, metadata, checkpoint_dir, *, config=None):
    if args.batch_size % jax.device_count():
        raise ValueError(f"--batch-size must be divisible by {jax.device_count()} devices")
    config = config or TrainConfig(
        model=softskill.model_config(args.action_horizon),
        weight_loader=_weight_loaders.CheckpointWeightLoader(str(args.base_params)),
    )
    mesh = sharding.make_mesh(1)
    data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    stream = batches(samples, args.batch_size, args.num_workers, data)
    batch = next(stream)
    train_rng, init_rng = jax.random.split(jax.random.key(42))
    manager = _checkpoints.initialize_checkpoint_dir(
        checkpoint_dir,
        keep_period=args.save_interval,
        resume=args.resume,
        overwrite=args.overwrite,
        sequential_save=metadata.get("model") == "rl_token" and metadata["optimizer"] == "adamw",
    )
    run = None
    try:
        resume = manager.latest_step() is not None
        if args.resume and not resume:
            raise FileNotFoundError(f"No completed checkpoint in {checkpoint_dir}")
        if resume:
            saved = checkpoint_dir / str(manager.latest_step()) / "assets" / "softskill.json"
            if json.loads(saved.read_text()) != metadata:
                raise ValueError(f"Training configuration differs from {saved}")
        print(f"Initializing {metadata.get('model', 'π0.5')} on {jax.devices()}", flush=True)
        state, layout = init_train_state(config, init_rng, mesh, resume=resume)
        if resume:
            state = _checkpoints.restore_state(manager, state, layout)
        start = int(state.step)
        if start >= args.num_train_steps:
            print(f"Already completed {start} steps")
            return
        if not args.no_wandb:
            import wandb

            run = wandb.init(
                project="SoftSkill",
                name=checkpoint_dir.name,
                config={
                    **metadata,
                    "num_train_steps": args.num_train_steps,
                    "save_interval": args.save_interval,
                },
            )
        update = jax.jit(
            functools.partial(train_step, config),
            in_shardings=(replicated, layout, data),
            out_shardings=(layout, replicated),
            donate_argnums=(1,),
        )
        history = []
        for step in tqdm(
            range(start + 1, args.num_train_steps + 1), initial=start, total=args.num_train_steps
        ):
            with sharding.set_mesh(mesh):
                state, info = update(train_rng, state, batch)
            history.append(info)
            if step == start + 1 or step % 100 == 0 or step == args.num_train_steps:
                metrics = jax.device_get(jax.tree.map(jnp.mean, common_utils.stack_forest(history)))
                tqdm.write(f"Step {step} | " + ", ".join(f"{k}={v:.5g}" for k, v in metrics.items()))
                if run is not None:
                    run.log(metrics, step=step)
                history.clear()
            if step % args.save_interval == 0 or step == args.num_train_steps:
                print(f"Saving checkpoint {step} in {checkpoint_dir}", flush=True)
                _checkpoints.save_state(manager, state, step, stats, metadata)
                print(f"Saved checkpoint {checkpoint_dir / str(step)}", flush=True)
            if step < args.num_train_steps:
                batch = next(stream)
        manager.wait_until_finished()
    finally:
        manager.close()
        if run is not None:
            run.finish()
