"""Train a temporal stage predictor from annotated demonstrations and a frozen RL-token model."""

import argparse
import dataclasses
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from data_collection.core.config import add_task_argument, prompts_for
from rl.inputs import ROOT, TOKENIZER, resolve_source
from rl.stage_data import episode_files, extract_episode, frozen_encoder, labels_for, split_episodes

sys.path.insert(0, str(ROOT / "third_party/openpi"))


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    add_task_argument(parser)
    parser.add_argument("--checkpoint-dir", type=Path, required=True, help="Frozen RL-token step directory")
    parser.add_argument("--dataset-dir", type=Path, help="LeRobot directory containing meta/info.json")
    parser.add_argument("--annotations", type=Path, help="Reviewed JSON or prepare_stages.py NPZ")
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--num-train-steps", type=int, default=5000, help="Total target updates")
    parser.add_argument("--batch-size", type=int, default=128, help="Training windows per update")
    parser.add_argument("--encode-batch-size", type=int, default=4, help="Frames per frozen VLA pass")
    parser.add_argument(
        "--save-interval", type=int, default=1000, help="Updates between validation and saves"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--exp-name", help="Defaults to the task name")
    parser.add_argument(
        "--resume", action="store_true", help="Continue extraction or training for this experiment"
    )
    args = parser.parse_args()
    args.exp_name = args.exp_name or args.task
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", args.exp_name):
        parser.error("Use a single directory name for --exp-name")
    if min(args.num_train_steps, args.batch_size, args.encode_batch_size, args.save_interval) < 1:
        parser.error("Step counts and batch sizes must be positive")
    args.annotations = args.annotations or ROOT / "rl/annotations" / f"{args.task}.json"
    try:
        source = resolve_source(args, rl_token=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return args, source


def fingerprint(files):
    # Detect regenerated Orbax weights or reordered data without hashing entire image archives.
    digest = hashlib.sha256()
    for path in files:
        stat = path.stat()
        digest.update(str((path.resolve(), stat.st_size, stat.st_mtime_ns)).encode())
    return digest.hexdigest()


def features(output, episodes, labels, config, encoder_factory, batch_size):
    cache = output / "features"
    cache.mkdir(exist_ok=True)
    n = labels["offsets"][-1]
    tokens = np.empty((n, config.token_dim), np.float32)
    states = np.empty((n, config.state_dim), np.float32)
    encoder = None
    for i, (path, instructions) in enumerate(episodes):
        start, stop = labels["offsets"][i : i + 2]
        dest = cache / f"episode_{labels['episode_index'][i]:06d}.npz"
        if dest.exists():
            with np.load(dest, allow_pickle=False) as archive:
                tokens[start:stop] = archive["z_rl"]
                states[start:stop] = archive["state"]
            continue
        if encoder is None:
            encoder = encoder_factory()
        z, s = extract_episode(encoder, path, instructions, batch_size)
        if z.shape != tokens[start:stop].shape or s.shape != states[start:stop].shape:
            raise ValueError(f"Unexpected token or state shape for {path}")
        tokens[start:stop], states[start:stop] = z, s
        temp = dest.with_suffix(".tmp.npz")
        np.savez(temp, z_rl=z, state=s)
        temp.replace(dest)
        print(f"Encoded episode {i + 1}/{len(episodes)} | {stop}/{n} frames")
    return tokens, states


def main():
    args, (step, data, stats_dir) = parse_args()
    import jax
    from openpi.shared import normalize

    from rl.models.stage_predictor import StageConfig
    from rl.stage_training import train

    if jax.default_backend() != "gpu":
        raise SystemExit("Stage training requires an NVIDIA GPU. Run bash training/install.sh.")
    try:
        prompts = prompts_for(args.task)
        labels = labels_for(data, args.annotations)
        if len(labels["tags"]) != len(prompts):
            raise ValueError("Annotation stage count differs from the selected task")
        episodes = episode_files(data, labels, prompts)
    except (OSError, KeyError, ValueError) as exc:
        raise SystemExit(
            f"Cannot align {args.annotations} with {data}: {exc}\n"
            "Use --annotations for the matching episodes in task stage order."
        ) from exc
    config = StageConfig(stage_count=len(prompts))
    groups = split_episodes(len(episodes))
    stats = normalize.load(stats_dir)
    output = args.output_dir.resolve() / "checkpoints/stage_predictor" / args.exp_name
    manifest = output / "run.json"
    files = [
        step / "params/_METADATA",
        step / "params/manifest.ocdbt",
        stats_dir / "norm_stats.json",
        args.tokenizer,
        data / "meta/tasks.jsonl",
        *(path for path, _ in episodes),
    ]
    metadata = dict(
        model="stage_predictor",
        task=args.task,
        repo_id=args.repo_id,
        action_horizon=args.action_horizon,
        token_experiment=step.parent.name,
        token_step=step.name,
        config=dataclasses.asdict(config),
        prompts=prompts,
        tags=labels["tags"].tolist(),
        batch_size=args.batch_size,
        splits={name: labels["episode_index"][group].tolist() for name, group in groups.items()},
        inputs=fingerprint(files),
        annotations_sha256=hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
        token_manifest=hashlib.sha256((step / "params/manifest.ocdbt").read_bytes()).hexdigest(),
    )
    if args.resume:
        if not manifest.exists() or json.loads(manifest.read_text()) != metadata:
            raise ValueError(
                f"Missing or incompatible run at {output}. Check inputs or use a new --exp-name."
            )
    else:
        if output.exists():
            raise SystemExit(f"{output} exists. Use --resume or a new --exp-name.")
        output.mkdir(parents=True)
        manifest.write_text(json.dumps(metadata, indent=2))
    print(f"{args.task} | {config.classes} classes | {output}")
    print(" → ".join(prompts))
    print("Episodes | " + " | ".join(f"{key} {len(ids)}" for key, ids in groups.items()))
    tokens, states = features(
        output,
        episodes,
        labels,
        config,
        lambda: frozen_encoder(step, stats, args.action_horizon, args.tokenizer),
        args.encode_batch_size,
    )
    train(args, config, output, metadata, labels, groups, tokens, states, stats)


if __name__ == "__main__":
    main()
