"""Frame-aligned stage supervision and causal windows over frozen RL tokens."""

import io
import itertools
import json
from pathlib import Path

import numpy as np

from rl.prepare_stages import episode_lengths, prepare

ROOT = Path(__file__).resolve().parents[1]


def labels_for(data, path):
    lengths = episode_lengths(data)
    if path.suffix == ".json":
        return prepare(json.loads(path.read_text()), lengths)
    with np.load(path, allow_pickle=False) as archive:
        labels = dict(archive)
    ids, offsets = labels["episode_index"], labels["offsets"]
    if not len(ids) or not np.array_equal(ids, np.unique(ids)):
        raise ValueError("Expected distinct, ordered episode IDs")
    expected = np.cumsum([0, *(lengths[i] for i in ids)])
    if not np.array_equal(offsets, expected):
        raise ValueError("Label offsets disagree with LeRobot episode lengths")
    classes = 2 * len(labels["tags"]) + 1
    targets, phase = labels["targets"], labels["phase"]
    if (
        targets.shape != (expected[-1], classes)
        or phase.shape != (expected[-1],)
        or not np.allclose(targets.sum(axis=-1), 1)
        or np.any(targets < 0)
        or np.any((phase < 0) | (phase >= classes))
    ):
        raise ValueError("Invalid stage labels")
    return labels


def frame_prompts(task_indices, tasks, expected):
    # LeRobot task IDs are arbitrary. Look up the recorded instruction at every frame.
    prompts = [tasks[i] for i in task_indices]
    sequence = [text for text, _ in itertools.groupby(prompts)]
    if sequence != list(expected):
        raise ValueError(
            f"Recorded prompts {sequence} do not follow {expected}. "
            "Use the matching task and a dataset converted without a fixed --task override."
        )
    return prompts


def episode_files(data, labels, prompts):
    import pyarrow.parquet as pq

    info = json.loads((data / "meta/info.json").read_text())
    tasks = {}
    for line in (data / "meta/tasks.jsonl").read_text().splitlines():
        task = json.loads(line)
        tasks[task["task_index"]] = task["task"]
    episodes = []
    for ep, length in zip(labels["episode_index"], np.diff(labels["offsets"]), strict=True):
        path = data / info["data_path"].format(episode_index=ep, episode_chunk=ep // info["chunks_size"])
        table = pq.read_table(path, columns=["episode_index", "frame_index", "task_index"])
        if (
            len(table) != length
            or not np.all(np.asarray(table["episode_index"]) == ep)
            or not np.array_equal(np.asarray(table["frame_index"]), np.arange(length))
        ):
            raise ValueError(f"Frame order or length mismatch in {path}")
        episodes.append((path, frame_prompts(table["task_index"].to_pylist(), tasks, prompts)))
    return episodes


def frozen_encoder(step, stats, horizon, tokenizer):
    import jax
    import jax.numpy as jnp
    from openpi.models import model
    from openpi.policies import softskill
    from openpi.shared import nnx_utils

    from rl.models.rl_token import RLTokenConfig

    config = RLTokenConfig(action_horizon=horizon)
    network = config.load(model.restore_params(step / "params", dtype=jnp.bfloat16))
    network.eval()
    encode = nnx_utils.module_jit(network.observation_token)
    transform = softskill.inputs(config, stats, tokenizer)

    def extract(rows, batch_size):
        samples = [transform(row) for row in rows]
        size = len(samples)
        samples.extend([samples[-1]] * (batch_size - size))
        batch = jax.tree.map(lambda *arrays: np.stack(arrays), *samples)
        tokens = encode(model.Observation.from_dict(batch))
        return np.asarray(tokens)[:size], batch["state"][:size]

    return extract


def extract_episode(encoder, path, prompts, batch_size):
    import pyarrow.parquet as pq
    from PIL import Image

    tokens, states = [], []
    cursor = 0
    columns = ["front_image", "wrist_image", "state"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
        rows = []
        for record in batch.to_pylist():
            row = {"observation/state": np.asarray(record["state"], np.float32), "prompt": prompts[cursor]}
            for key in columns[:2]:
                with Image.open(io.BytesIO(record[key]["bytes"])) as image:
                    row["observation/" + key] = np.asarray(image.convert("RGB"))
            rows.append(row)
            cursor += 1
        z, s = encoder(rows, batch_size)
        tokens.append(z)
        states.append(s)
    return np.concatenate(tokens), np.concatenate(states)


def split_episodes(count):
    """Match the original five folds. Keep short example datasets entirely for training."""
    ids = np.arange(count)
    if count < 5:
        return {"train": ids, "val": ids[:0], "test": ids[:0]}
    return {"train": ids[(ids % 5 != 0) & (ids % 5 != 4)], "val": ids[::5], "test": ids[4::5]}


def causal_indices(frames, starts, strides, window=16):
    """Simulate queries ending at each sampled frame. Slot 0 always holds the current query."""
    frames, starts, strides = np.broadcast_arrays(frames, starts, strides)
    origin = starts + (frames - starts) % strides
    indices = np.maximum(frames[:, None] - strides[:, None] * np.arange(window), origin[:, None])
    valid = np.ones(indices.shape, dtype=bool)
    valid[:, 1:] = (frames - starts >= strides)[:, None]
    return indices, valid


def windows(tokens, state, offsets, frames, strides, window=16):
    starts = offsets[np.searchsorted(offsets, frames, side="right") - 1]
    idx, valid = causal_indices(frames, starts, strides, window)
    return (
        np.where(valid[..., None], tokens[idx], 0),
        np.where(valid[..., None], state[idx], 0),
        state[frames],
    )
