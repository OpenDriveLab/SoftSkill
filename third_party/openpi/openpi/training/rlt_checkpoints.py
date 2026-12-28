"""Orbax checkpoints for the offline and online actor-critic models."""

import json
from pathlib import Path

import orbax.checkpoint as ocp
from openpi.shared import array_typing as at
from openpi.training import checkpoints


class RLTManager(ocp.CheckpointManager):
    def metrics(self, step):
        # Original Stage B/C runs have no metrics item. Orbax 0.11 probes it on every restore.
        return None


def manager(folder, *, read_only=False):
    return RLTManager(
        Path(folder).resolve(),
        item_handlers={
            "assets": checkpoints.CallbackHandler(),
            "train_state": ocp.PyTreeCheckpointHandler(),
            "params": ocp.PyTreeCheckpointHandler(),
        },
        options=ocp.CheckpointManagerOptions(
            create=not read_only, read_only=read_only, enable_async_checkpointing=False,
            max_to_keep=None if read_only else 1, keep_period=None if read_only else 20_000,
        ),
    )


def save_actor_status(directory, status):
    path = Path(directory) / "actor_status.json"
    payload = json.dumps(status, indent=2) + "\n"
    if path.is_file() and path.read_text() == payload:
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(payload)
    temp.replace(path)


def save_state(manager, state, step, *, actor_status=None):
    def save_assets(directory):
        if actor_status is not None:
            save_actor_status(directory, actor_status)

    with at.disable_typechecking():
        train_state, params = checkpoints._split_params(state)
    manager.save(step, {"assets": save_assets, "train_state": train_state, "params": {"params": params}})


restore_state = checkpoints.restore_state
