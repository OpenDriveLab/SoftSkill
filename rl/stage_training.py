"""Supervised training on a frozen cache of demonstration features."""

import dataclasses
import json

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.training import checkpoints, optimizer
from openpi.training.utils import TrainState

from rl.models.stage_predictor import StagePredictor
from rl.stage_data import windows


def initialize(config):
    head = StagePredictor(config, nnx.Rngs(42))
    graph, params = nnx.split(head)
    schedule = optimizer.CosineDecaySchedule(warmup_steps=200, peak_lr=1e-3, decay_steps=5000, decay_lr=1e-5)
    tx = optimizer.create_optimizer(optimizer.AdamW(), schedule)
    return TrainState(
        step=jnp.array(0), params=params, model_def=graph, tx=tx, opt_state=tx.init(params), ema_decay=None
    )


@jax.jit
def update(state, inputs, targets):
    head = nnx.merge(state.model_def, state.params)
    head.train()
    rng = jax.random.fold_in(jax.random.key(42), state.step)
    loss, grads = nnx.value_and_grad(lambda m: m.loss(rng, inputs, targets))(head)
    updates, opt_state = state.tx.update(grads, state.opt_state, state.params)
    params = optax.apply_updates(state.params, updates)
    return dataclasses.replace(state, step=state.step + 1, params=params, opt_state=opt_state), loss


@jax.jit
def predict(state, inputs):
    head = nnx.merge(state.model_def, state.params)
    head.eval()
    return jax.nn.log_softmax(head(*inputs))


def accepted_phases(predictions, patience=2):
    """Confirm forward transitions. A direct jump to the next critical stage can skip a short gap."""
    accepted = []
    phase, candidate, count = 0, -1, 0
    for pred in predictions:
        count = count + 1 if pred == candidate else 1
        candidate = pred
        if count >= patience and phase < pred <= phase + 1 + phase % 2:
            phase = pred
        accepted.append(phase)
    return np.asarray(accepted)


def rows_for(offsets, episodes, stride=1):
    return np.concatenate([np.arange(offsets[i], offsets[i + 1], stride) for i in episodes])


def evaluate(state, config, tokens, states, labels, episodes, batch_size):
    offsets = labels["offsets"]
    rows = rows_for(offsets, episodes, config.stride)
    results = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        padded = np.pad(batch, (0, batch_size - len(batch)), mode="edge")
        inputs = windows(tokens, states, offsets, padded, config.stride, config.window)
        results.append(np.asarray(predict(state, inputs))[: len(batch)])
    log_probs = np.concatenate(results)
    truth = labels["phase"][rows]
    raw = log_probs.argmax(axis=1)
    cuts = np.searchsorted(rows, offsets[episodes[1:]])
    phases = np.concatenate([accepted_phases(x) for x in np.split(raw, cuts)])
    return dict(
        queries=len(rows),
        loss=float(-np.mean(np.sum(labels["targets"][rows] * log_probs, axis=1))),
        accuracy=float(np.mean(raw == truth)),
        accepted_accuracy=float(np.mean(phases == truth)),
    )


def train(args, config, output, metadata, labels, groups, tokens, states, stats):
    offsets = labels["offsets"]
    train_rows = rows_for(offsets, groups["train"])
    state = initialize(config)
    layout = jax.tree.map(lambda x: x.sharding, state)
    # The experiment directory already contains the input manifest and the episode cache.
    with checkpoints.initialize_checkpoint_dir(output, keep_period=1, resume=True) as manager:
        if manager.latest_step() is not None:
            state = checkpoints.restore_state(manager, state, layout)
        start = int(state.step)
        if start >= args.num_train_steps:
            print(f"Already completed {start} steps")
        for step in range(start + 1, args.num_train_steps + 1):
            # Key sampling by step so that resuming gives the same batches and dropout.
            rng = np.random.default_rng([42, step])
            frames = rng.choice(train_rows, args.batch_size, replace=len(train_rows) < args.batch_size)
            strides = rng.integers(
                config.stride - config.jitter, config.stride + config.jitter + 1, len(frames)
            )
            inputs = windows(tokens, states, offsets, frames, strides, config.window)
            state, loss = update(state, inputs, labels["targets"][frames])
            if step == start + 1 or step % 100 == 0 or step == args.num_train_steps:
                print(f"Step {step} | training loss {float(loss):.5f}")
            if step % args.save_interval and step != args.num_train_steps:
                continue
            validation = None
            if len(groups["val"]):
                validation = evaluate(state, config, tokens, states, labels, groups["val"], args.batch_size)
                print(f"Validation | {validation}")
            checkpoints.save_state(manager, state, step, stats, {**metadata, "validation": validation})
            print(f"Saved checkpoint {output / str(step)}")
        if len(groups["val"]):

            def validation_loss(step):
                path = output / str(step) / "assets/softskill.json"
                return json.loads(path.read_text())["validation"]["loss"]

            selected = min(manager.all_steps(), key=validation_loss)
            if selected != int(state.step):
                state = checkpoints.restore_state(manager, state, layout, step=selected)
            test = evaluate(state, config, tokens, states, labels, groups["test"], args.batch_size)
            report = dict(step=selected, validation_loss=validation_loss(selected), test=test)
            print(f"Selected by validation loss | {report}")
        else:
            report = dict(step=int(state.step), validation_loss=None, test=None)
            print("Fewer than five episodes. Training only, no held-out metrics.")
        (output / "selection.json").write_text(json.dumps(report, indent=2))
