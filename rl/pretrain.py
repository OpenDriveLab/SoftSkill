"""Original RLT Stage B on labelled robot interactions, isolated by critical segment."""

import argparse
import functools
import json
import sys
from pathlib import Path

import jax

from data_collection.core.config import add_task_argument
from rl.inputs import ROOT
from rl.learner import read_run, segment
from rl.models.actor_critic import offline_config
from rl.replay import CHUNK, replay_clips

sys.path.insert(0, str(ROOT / "third_party/openpi"))
from openpi.training import data_loader_rlt, rlt_checkpoints, sharding, train_rlt_ac


def train_stage(config, clips, folder, steps):
    dataset = data_loader_rlt.RLTChunkTransitionDataset(clips, CHUNK)
    batch_size = min(config.batch_size, len(dataset))
    print(f"{folder} | {len(dataset)} transitions | batch {batch_size}")
    mesh = sharding.make_mesh(1)
    data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    if batch_size % jax.device_count():
        raise ValueError("Batch size must be divisible by the number of GPUs")
    loader = data_loader_rlt.RLTDataLoader(dataset, batch_size, sharding=data, seed=42)
    key, init = jax.random.split(jax.random.key(42))
    state, layout = train_rlt_ac.init_train_state(config, init, mesh)
    update = jax.jit(
        functools.partial(train_rlt_ac.train_step, config),
        in_shardings=(rep, layout, data),
        out_shardings=(layout, rep),
        donate_argnums=(1,),
    )
    with rlt_checkpoints.manager(folder) as manager:
        for i, batch in zip(range(steps), loader):
            with sharding.set_mesh(mesh):
                state, info = update(key, state, batch)
            if i % 1000 == 0 or i == steps - 1:
                print(
                    f"Step {i} | critic {float(info['critic_loss']):.5f} | actor {float(info['actor_loss']):.5f}"
                )
            if (i and i % 10000 == 0) or i == steps - 1:
                # The original Stage B script names saves by zero-based loop index.
                rlt_checkpoints.save_state(manager, state, i)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_task_argument(parser)
    parser.add_argument("--buffer-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--num-train-steps", type=int, default=20000)
    parser.add_argument("--critic-warmup", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    if (
        args.batch_size < 1
        or args.critic_warmup < 0
        or args.num_train_steps <= args.critic_warmup + args.critic_warmup % 2
    ):
        parser.error("Use a positive batch size and allow one actor update after warmup")
    if jax.default_backend() != "gpu":
        parser.error("An NVIDIA GPU is required. Run bash training/install.sh.")
    path = args.buffer_dir
    if (path / "buffer").is_dir():
        path = path / "buffer"
    if not (path / "clip_lengths.npy").is_file():
        parser.error("Expected an RLT replay buffer with labelled clips")
    try:
        saved = read_run(path.parent, args.task, kind="online")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    prompts = saved["prompts"]
    groups = {i: [] for i in range(1, len(prompts) + 1)}
    for i, clip in replay_clips(path, len(prompts)):
        groups[i].append(clip)
    if not any(groups.values()):
        parser.error("Empty replay")
    if args.run_dir.exists():
        parser.error("Choose a new --run-dir")
    args.run_dir.mkdir(parents=True)
    metadata = dict(version=2, kind="offline", task=args.task, prompts=prompts, source=saved["source"])
    (args.run_dir / "run.json").write_text(json.dumps(metadata, indent=2))
    cfg = offline_config(args.batch_size, args.critic_warmup)
    for i, clips in groups.items():
        if clips:
            train_stage(cfg, clips, segment(args.run_dir, len(prompts), i), args.num_train_steps)
        else:
            print(f"Stage {i} | no clips, retaining VLA control")


if __name__ == "__main__":
    main()
