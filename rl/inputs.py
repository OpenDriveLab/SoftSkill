"""Locate the policy, normalization statistics and corresponding local LeRobot data."""

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = Path.home() / ".cache/openpi/big_vision/paligemma_tokenizer.model"


def resolve_source(args, *, rl_token=False):
    step = args.checkpoint_dir.resolve()
    if not (step / "params" / "_METADATA").is_file():
        raise ValueError(f"Expected a saved model step with params/_METADATA in {step}")
    assets = step / "assets"
    marker = assets / "softskill.json"
    if not marker.is_file():
        raise ValueError(f"Missing {marker}. Select a SoftSkill training step.")
    saved = json.loads(marker.read_text())
    if rl_token:
        if saved.get("model") != "rl_token":
            raise ValueError("Expected an RL-token checkpoint from rl/train_rl_token.sh")
    elif saved.get("model") or saved.get("gesture_action_mode") != "gesture_continuous":
        raise ValueError("Expected a continuous-gesture π0.5 checkpoint from training/train.sh")
    args.action_horizon = saved.get("action_horizon")
    args.repo_id = saved.get("repo_id")
    if not isinstance(args.action_horizon, int) or args.action_horizon < 1:
        raise ValueError(f"Invalid action_horizon in {marker}")
    name = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"
    if not isinstance(args.repo_id, str) or not re.fullmatch(f"{name}(/{name})?", args.repo_id):
        raise ValueError("Expected a local dataset ID such as softskill/page_turning__gesture_continuous")
    stats_dir = assets / args.repo_id
    if not (stats_dir / "norm_stats.json").is_file():
        raise ValueError(f"Missing normalization statistics in {stats_dir}")
    # Moving the RL run to a larger disk must not change which SFT dataset is read.
    checkpoints = step.parent.parent.parent
    sft_root = checkpoints.parent if checkpoints.name == "checkpoints" else ROOT
    data = Path(os.environ.get("HF_LEROBOT_HOME", sft_root / "lerobot")).expanduser() / args.repo_id
    data = (args.dataset_dir or data).resolve()
    if not (data / "meta/info.json").is_file():
        raise ValueError(
            f"Missing LeRobot dataset at {data}. Pass --dataset-dir with the converted SFT dataset."
        )
    if not args.tokenizer.is_file():
        raise ValueError(f"Missing {args.tokenizer}. Use --tokenizer to select a local tokenizer.")
    return step, data, stats_dir
