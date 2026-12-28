# Adapted by SoftSkill for local runs with explicit model metadata.
from __future__ import annotations

import asyncio
import concurrent.futures as futures
import dataclasses
import json
from pathlib import Path
import shutil
from typing import Protocol

from etils import epath
import jax
import orbax.checkpoint as ocp
import orbax.checkpoint.future as future

from openpi.shared import array_typing as at
import openpi.shared.normalize as _normalize
import openpi.training.utils as training_utils


class BlockingTrainState(ocp.CheckpointHandler):
    """Finish the optimizer PyTree before Orbax stages the model PyTree on the host."""

    def __init__(self):
        self.tree = ocp.PyTreeCheckpointHandler(save_concurrent_gb=2, restore_concurrent_gb=3)

    def save(self, directory, args):
        self.tree.save(directory, args=dataclasses.replace(args, enable_pinned_host_transfer=False))

    def restore(self, directory, args):
        return self.tree.restore(directory, args=args)

    def metadata(self, directory):
        return self.tree.metadata(directory)

    def finalize(self, directory):
        self.tree.finalize(directory)

    def close(self):
        self.tree.close()


@ocp.args.register_with_handler(BlockingTrainState, for_save=True)
class TrainStateSave(ocp.args.PyTreeSave): ...


@ocp.args.register_with_handler(BlockingTrainState, for_restore=True)
class TrainStateRestore(ocp.args.PyTreeRestore): ...


def initialize_checkpoint_dir(
    checkpoint_dir: Path | str, *, keep_period: int, resume: bool, overwrite: bool = False,
    sequential_save: bool = False,
) -> ocp.CheckpointManager:
    if overwrite and resume:
        raise ValueError("Cannot overwrite and resume the same run")
    checkpoint_dir = Path(checkpoint_dir)
    if overwrite and checkpoint_dir.exists():
        if checkpoint_dir.is_symlink() or checkpoint_dir.resolve() != checkpoint_dir.absolute():
            raise ValueError(f"Refusing to overwrite a linked checkpoint directory: {checkpoint_dir}")
        print(f"Removing previous checkpoints in {checkpoint_dir}", flush=True)
        shutil.rmtree(checkpoint_dir)
    if checkpoint_dir.exists() and not resume:
        raise FileExistsError(f"{checkpoint_dir} exists. Use --exp-name, --resume or --overwrite.")
    checkpoint_dir.mkdir(parents=True, exist_ok=resume)
    checkpoint_dir = epath.Path(checkpoint_dir).resolve()

    # Orbax must reserve more than one whole shard. The largest π0.5 parameter
    # on one GPU needs 2,415,919,104 bytes, so 2 decimal GB cannot save it.
    mngr = ocp.CheckpointManager(
        checkpoint_dir,
        item_handlers={
            "assets": CallbackHandler(),
            "train_state": BlockingTrainState() if sequential_save else ocp.PyTreeCheckpointHandler(
                save_concurrent_gb=2, restore_concurrent_gb=3
            ),
            "params": ocp.PyTreeCheckpointHandler(save_concurrent_gb=3, restore_concurrent_gb=3),
        },
        options=ocp.CheckpointManagerOptions(
            # Orbax reads metrics when reopening a run. Rank by step to retain the latest.
            best_fn=lambda metrics: metrics["step"],
            max_to_keep=1,
            keep_period=keep_period,
            create=False,
            enable_async_checkpointing=False,
        ),
    )

    return mngr


def save_state(checkpoint_manager, state, step, stats, metadata):
    def save_assets(directory: epath.Path):
        _normalize.save(directory / metadata["repo_id"], stats)
        (directory / "softskill.json").write_text(json.dumps(metadata, indent=2))

    # Split params that can be used for inference into a separate item.
    with at.disable_typechecking():
        train_state, params = _split_params(state)
    items = {
        "assets": save_assets,
        "train_state": train_state,
        "params": {"params": params},
    }
    checkpoint_manager.save(step, items, metrics={"step": step})


def restore_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: training_utils.TrainState,
    layout: training_utils.TrainState,
    step: int | None = None,
) -> training_utils.TrainState:
    with at.disable_typechecking():
        # Split params that can be used for inference into a separate item.
        train_state, params = _split_params(state)
        train_layout, param_layout = _split_params(layout)
        items = {"train_state": train_state, "params": {"params": params}}
        shardings = {"train_state": train_layout, "params": {"params": param_layout}}
        restored = checkpoint_manager.restore(
            step, items=items, restore_kwargs={
                name: {"restore_args": ocp.checkpoint_utils.construct_restore_args(item, shardings[name])}
                for name, item in items.items()
            },
        )
    return _merge_params(restored["train_state"], restored["params"])


class Callback(Protocol):
    def __call__(self, directory: epath.Path) -> None: ...


class CallbackHandler(ocp.AsyncCheckpointHandler):
    """A CheckpointHandler for calling an arbitrary function asynchronously. Only for saving, not for restoring."""

    def save(self, directory: epath.Path, args: CallbackSave):
        if jax.process_index() == 0:
            args.callback(directory)

    async def async_save(self, directory: epath.Path, args: CallbackSave) -> list[futures.Future]:
        return [future.CommitFutureAwaitingContractedSignals(asyncio.to_thread(self.save, directory, args))]

    def restore(self, *args, **kwargs):
        raise NotImplementedError("CallbackHandler does not support restore")


@ocp.args.register_with_handler(CallbackHandler, for_save=True)
@dataclasses.dataclass
class CallbackSave(ocp.args.CheckpointArgs):
    callback: Callback


@ocp.args.register_with_handler(CallbackHandler, for_restore=True)
class CallbackRestore(ocp.args.CheckpointArgs): ...


def _split_params(state: training_utils.TrainState) -> tuple[training_utils.TrainState, at.Params]:
    if state.ema_params is not None:
        params = state.ema_params
        train_state = dataclasses.replace(state, ema_params=None)
    else:
        params = state.params
        train_state = dataclasses.replace(state, params={})
    return train_state, params


def _merge_params(train_state: training_utils.TrainState, params: dict[str, at.Params]) -> training_utils.TrainState:
    # Revert the logic inside `_split_params`. Assumes that existence of `params` means that EMA params were used during the split.
    if train_state.params:
        return dataclasses.replace(train_state, ema_params=params["params"])
    return dataclasses.replace(train_state, params=params["params"])
