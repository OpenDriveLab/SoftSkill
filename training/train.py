"""Convert recordings, compute normalization statistics and fine-tune dual-camera π0.5."""

import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/openpi"))

NAME = "pi05_dexhand_gesture_dualcam_lora"
CACHE = Path.home() / ".cache/openpi"
BASE = CACHE / "openpi-assets/checkpoints/pi05_base/params"
TOKENIZER = CACHE / "big_vision/paligemma_tokenizer.model"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--repo-id", required=True, help="Local dataset name, e.g. dexhand/wash_the_rice_rgb_100_ck64"
    )
    parser.add_argument("--gesture-action-mode", choices=["gesture_continuous"], default="gesture_continuous")
    parser.add_argument("--num-train-steps", type=int, default=300_000)
    parser.add_argument("--save-interval", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--action-horizon", type=int, default=64)
    parser.add_argument("--exp-name")
    parser.add_argument("--task", help="Override all CSV prompts with one instruction")
    parser.add_argument("--num-workers", type=int, default=2, help="Data loader workers (default 2)")
    parser.add_argument("--base-params", type=Path, default=BASE)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("."), help="Root for datasets, stats and checkpoints"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Stop after conversion and normalization")
    mode.add_argument("--resume", action="store_true", help="Continue from the latest saved step")
    mode.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the selected experiment's checkpoint directory and train from scratch",
    )
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    args.repo_id = args.repo_id.removesuffix("__gesture_continuous")
    args.exp_name = args.exp_name or args.repo_id.replace("/", "_")
    segment = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"
    if not re.fullmatch(f"{segment}(/{segment})?", args.repo_id) or not re.fullmatch(segment, args.exp_name):
        parser.error("Use a dataset ID like dexhand/name and a single experiment directory name")
    if (
        min(args.action_horizon, args.batch_size, args.num_train_steps, args.save_interval) < 1
        or args.num_workers < 0
    ):
        parser.error("Use positive sizes and intervals, and a non-negative worker count")
    return args


def model_files(args):
    # Use the same cache as OpenPI. Only fetch the standard assets, never a custom path.
    import shutil
    import subprocess
    from tempfile import TemporaryDirectory

    import gcsfs

    for path, default, source in (
        (args.tokenizer, TOKENIZER, "big_vision/paligemma_tokenizer.model"),
        (args.base_params, BASE, "openpi-assets/checkpoints/pi05_base/params"),
    ):
        if path.exists() or (args.resume and default == BASE):
            continue
        if path != default:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading gs://{source}", flush=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            target = Path(temp) / path.name
            if default == BASE and shutil.which("gsutil"):
                target.mkdir()
                subprocess.run(["gsutil", "-m", "cp", "-r", f"gs://{source}/*", str(target)], check=True)
            else:
                gcsfs.GCSFileSystem(token="anon").get(source, str(target), recursive=default == BASE)
            target.rename(path)


def main():
    args = parse_args()
    os.environ.setdefault("WANDB_MODE", "offline")
    import jax
    from openpi.policies import softskill
    from openpi.shared import normalize

    from dataset.convert import convert
    from training.loader import Samples, compute_stats

    if not args.prepare_only and jax.default_backend() != "gpu":
        raise SystemExit(
            "Training requires an NVIDIA GPU. Run bash training/install.sh and verify the driver."
        )

    repo = f"{args.repo_id}__gesture_continuous"
    root = args.output_dir.resolve()
    data = Path(os.environ.get("HF_LEROBOT_HOME", root / "lerobot")).expanduser().resolve() / repo
    assets = root / "assets" / NAME / repo / f"h{args.action_horizon}_b{args.batch_size}"
    checkpoints = root / "checkpoints" / NAME / args.exp_name
    if args.resume and not any(
        path.parent.parent.name.isdecimal() for path in checkpoints.glob("*/assets/softskill.json")
    ):
        raise FileNotFoundError(f"No saved SoftSkill training step to resume in {checkpoints}")
    if checkpoints.exists() and not (args.prepare_only or args.resume or args.overwrite):
        raise SystemExit(
            f"{checkpoints} exists. Choose a new --exp-name, use --resume for a completed step, "
            "or use --overwrite to delete the existing checkpoints and start over."
        )
    print(f"[1/3] Converting {args.data_dir} to {data}", flush=True)
    convert(args.data_dir, data, repo, args.task)
    print(f"[2/3] Computing {args.action_horizon}-step statistics in {assets}", flush=True)
    stats = compute_stats(data, args.action_horizon, args.batch_size)
    normalize.save(assets, stats)
    if args.prepare_only:
        return

    from training.engine import train

    print(
        f"[3/3] Training {args.num_train_steps} steps | batch {args.batch_size} | {checkpoints}", flush=True
    )
    model_files(args)
    config = softskill.model_config(args.action_horizon)
    samples = Samples(config, data, repo, stats, args.tokenizer)
    metadata = dict(
        repo_id=repo,
        action_horizon=args.action_horizon,
        batch_size=args.batch_size,
        gesture_action_mode=args.gesture_action_mode,
    )
    train(args, samples, stats, metadata, checkpoints)
    print(f"Checkpoint directory: {checkpoints}")


if __name__ == "__main__":
    main()
