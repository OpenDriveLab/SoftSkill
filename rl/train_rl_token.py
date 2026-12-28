"""Train a 2048-dimensional RL token from a frozen dual-camera π0.5 LoRA checkpoint."""

import argparse
import dataclasses
import re
import sys
from pathlib import Path

from rl.inputs import ROOT, TOKENIZER, resolve_source

sys.path.insert(0, str(ROOT / "third_party/openpi"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--checkpoint-dir", required=True, type=Path, help="π0.5 step containing params/ and assets/"
    )
    parser.add_argument(
        "--dataset-dir", type=Path, help="Converted LeRobot v2.1 directory (defaults to the SFT dataset)"
    )
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument(
        "--optimizer",
        choices=["adamw", "adafactor"],
        default="adamw",
        help="Use AdamW (default) or Adafactor for lower memory use",
    )
    parser.add_argument("--num-train-steps", type=int, default=5000, help="Total target steps (default 5000)")
    parser.add_argument("--save-interval", type=int, default=1000, help="Steps between saves (default 1000)")
    parser.add_argument("--batch-size", type=int, default=1, help="Global batch size (default 1)")
    parser.add_argument("--num-workers", type=int, default=0, help="Data loader workers (default 0)")
    parser.add_argument("--output-dir", type=Path, default=ROOT, help="Root for RL-token checkpoints")
    parser.add_argument("--exp-name", help="Defaults to the π0.5 experiment name")
    parser.add_argument("--no-wandb", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Restore the latest saved RL-token step")
    mode.add_argument(
        "--overwrite", action="store_true", help="Delete previous RL-token checkpoints for this experiment"
    )
    args = parser.parse_args()
    if min(args.num_train_steps, args.save_interval, args.batch_size) < 1 or args.num_workers < 0:
        parser.error("Steps, interval and batch size must be positive. Worker count must be nonnegative.")
    try:
        return args, resolve_inputs(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def resolve_inputs(args):
    step, data, stats_dir = resolve_source(args)
    root = args.output_dir.resolve()
    name = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"
    exp = args.exp_name or step.parent.name
    if not re.fullmatch(name, exp):
        raise ValueError("Use a single directory name for --exp-name")
    output = root / "checkpoints/rl_token" / exp
    if any(path.is_relative_to(output.resolve()) for path in (data, step, args.tokenizer.resolve())):
        raise ValueError("The output experiment would contain an input. Choose another --exp-name.")
    if args.resume and not any(
        p.parent.parent.name.isdecimal() for p in output.glob("*/assets/softskill.json")
    ):
        raise ValueError(f"No saved RL-token step in {output}")
    if output.exists() and not (args.resume or args.overwrite):
        raise ValueError(f"{output} exists. Use a new --exp-name, --resume or --overwrite.")
    return step, data, stats_dir, output


@dataclasses.dataclass(frozen=True)
class FrozenPolicyLoader:
    params_path: Path

    def load(self, params):
        from openpi.models import model

        from rl.models.rl_token import TOKEN_WEIGHTS

        # The shared trainer validates all VLA leaves, including the trained LoRA adapters.
        # Only these four new subtrees should be initialized randomly.
        weights = model.restore_params(self.params_path, target_params=params)
        if set(weights).intersection(TOKEN_WEIGHTS):
            raise ValueError("This checkpoint already contains an RL token. Use the original π0.5 step.")
        return {**weights, **{key: params[key] for key in TOKEN_WEIGHTS}}


@dataclasses.dataclass(frozen=True)
class Adafactor:
    """Low-memory preset from OpenPI RLT with absolute learning rates and no momentum."""

    def create(self, lr, weight_decay_mask=None):
        import optax

        return optax.adafactor(
            learning_rate=lr,
            min_dim_size_to_factor=128,
            decay_rate=0.8,
            multiply_by_parameter_scale=False,
            clipping_threshold=1.0,
            momentum=None,
            eps=1e-30,
            factored=True,
            weight_decay_mask=weight_decay_mask,
        )


def main():
    args, (step, data, stats_dir, output) = parse_args()
    import jax
    from openpi.shared import normalize
    from openpi.training import optimizer

    from rl.models.rl_token import RLTokenConfig
    from training.engine import TrainConfig, train
    from training.loader import Samples

    if jax.default_backend() != "gpu":
        raise SystemExit("RL-token training requires an NVIDIA GPU. Run bash training/install.sh.")
    stats = normalize.load(stats_dir)
    if any(stats[k].mean.shape != (7,) for k in ("state", "actions")):
        raise ValueError("Expected six joints and one continuous gesture")
    config = TrainConfig(
        model=RLTokenConfig(action_horizon=args.action_horizon),
        weight_loader=FrozenPolicyLoader(step / "params"),
        optimizer=optimizer.AdamW() if args.optimizer == "adamw" else Adafactor(),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=500, peak_lr=1e-4, decay_steps=5000, decay_lr=1e-6
        ),
    )
    samples = Samples(config.model, data, args.repo_id, stats, args.tokenizer)
    metadata = dict(
        model="rl_token",
        repo_id=args.repo_id,
        action_horizon=args.action_horizon,
        gesture_action_mode="gesture_continuous",
        batch_size=args.batch_size,
        optimizer=args.optimizer,
        rl_token_dim=2048,
        decoder_context_dropout=config.model.decoder_context_dropout,
        sft_experiment=step.parent.name,
        sft_step=step.name,
    )
    print(
        f"Frozen π0.5: {step}\nDataset: {data}\n"
        f"RL token: {args.optimizer} | target step {args.num_train_steps} | {output}"
    )
    train(args, samples, stats, metadata, output, config=config)


if __name__ == "__main__":
    main()
