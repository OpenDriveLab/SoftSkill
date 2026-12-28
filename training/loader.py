"""LeRobot data and normalization for the seven-dimensional gesture policy."""

import jax
import numpy as np
import pyarrow.parquet as pq
from openpi import transforms as T
from openpi.models import model
from openpi.policies import softskill
from openpi.shared import normalize


def chunks(actions, horizon):
    """Match LeRobot delta timestamps, including padding within each episode."""
    indices = np.arange(len(actions))[:, None] + np.arange(horizon)
    return actions[np.minimum(indices, len(actions) - 1)]


def compute_stats(root, horizon, batch_size):
    # Read only numeric columns. Keep the same ordered full batches as the training recipe.
    states, actions = [], []
    for path in sorted((root / "data").glob("chunk-*/episode_*.parquet")):
        table = pq.read_table(path, columns=["state", "actions"])
        states.append(np.asarray(table["state"].to_pylist(), dtype=np.float32))
        actions.append(chunks(np.asarray(table["actions"].to_pylist(), dtype=np.float32), horizon))
    states, actions = np.concatenate(states), np.concatenate(actions)
    if len(states) < max(2, batch_size):
        raise ValueError(f"{len(states)} frames are insufficient for batch size {batch_size}")
    stats = {k: normalize.RunningStats() for k in ("state", "actions")}
    delta = T.DeltaActions(softskill.JOINT_MASK)
    for start in range(0, len(states) - batch_size + 1, batch_size):
        selected = slice(start, start + batch_size)
        batch = delta({"state": states[selected], "actions": actions[selected]})
        for key, accumulator in stats.items():
            accumulator.update(batch[key])
    return {key: value.get_statistics() for key, value in stats.items()}


class Samples:
    def __init__(self, config, root, repo_id, stats, tokenizer_path):
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

        self.dataset = LeRobotDataset(
            repo_id, root=root, delta_timestamps={"actions": [i / 30 for i in range(config.action_horizon)]}
        )
        self.transform = softskill.inputs(config, stats, tokenizer_path)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        return self.transform(
            {
                "observation/front_image": item["front_image"],
                "observation/wrist_image": item["wrist_image"],
                "observation/state": np.asarray(item["state"]),
                "actions": np.asarray(item["actions"]).copy(),
                "prompt": item["task"],
            }
        )


def collate(items):
    return jax.tree.map(lambda *arrays: np.stack(arrays), *items)


def batches(samples, batch_size, workers, sharding):
    import torch

    if len(samples) < batch_size:
        raise ValueError(f"{len(samples)} frames are insufficient for batch size {batch_size}")
    loader = torch.utils.data.DataLoader(
        samples,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        persistent_workers=workers > 0,
        multiprocessing_context="spawn" if workers else None,
        generator=torch.Generator().manual_seed(42),
        collate_fn=collate,
    )
    while True:
        for batch in loader:
            batch = jax.tree.map(lambda x: jax.make_array_from_process_local_data(sharding, x), batch)
            yield model.Observation.from_dict(batch), batch["actions"]
