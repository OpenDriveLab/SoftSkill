"""Serve a SoftSkill dual-camera π0.5 LoRA checkpoint over the OpenPI protocol."""

import argparse
import json
import logging
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/openpi"))

from openpi import transforms as T
from openpi.models import model
from openpi.policies import dexhand_gesture_dualcam_policy as dualcam
from openpi.policies import softskill
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.shared import nnx_utils, normalize

TOKENIZER = Path.home() / ".cache/openpi/big_vision/paligemma_tokenizer.model"


def load_stats(step, repo_id):
    assets = step / "assets"
    if repo_id:
        target = assets / repo_id
        if not target.is_dir():
            target = assets / f"{repo_id}__gesture_continuous"
        assets = target
    paths = list(assets.rglob("norm_stats.json"))
    if not paths:
        raise ValueError(f"No norm_stats.json under {assets}. Use the assets from the same training step.")
    if len(paths) > 1:
        raise ValueError(f"Found {len(paths)} norm_stats.json files under {assets}. Select one with --repo-id.")
    stats = normalize.load(paths[0].parent)
    for name in ("state", "actions"):
        if stats[name].mean.shape != (7,):
            raise ValueError(f"Expected six joints and one gesture for {name} in {paths[0]}")
    return stats


class Policy:
    def __init__(self, step, horizon, stats, tokenizer_path):
        config = softskill.model_config(horizon)
        self.prepare = softskill.inputs(config, stats, tokenizer_path)
        self.decode = T.compose(
            [
                T.Unnormalize(stats, use_quantiles=True),
                T.AbsoluteActions(softskill.JOINT_MASK),
                dualcam.DexhandGestureDualcamOutputs(),
            ]
        )
        network = config.load(model.restore_params(step / "params", dtype=jnp.bfloat16))
        self.sample = nnx_utils.module_jit(network.sample_actions)
        self.rng = jax.random.key(0)

    def infer(self, obs):
        inputs = self.prepare(dict(obs))
        batch = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], inputs)
        self.rng, key = jax.random.split(self.rng)
        actions = self.sample(key, model.Observation.from_dict(batch))
        return self.decode({"state": np.asarray(batch["state"][0]), "actions": np.asarray(actions[0])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir", type=Path, required=True, help="Step containing params/ and assets/"
    )
    parser.add_argument("--repo-id", help="Asset subdirectory if the checkpoint contains several datasets")
    parser.add_argument("--action-horizon", type=int, help="Defaults to checkpoint metadata, otherwise 32")
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    step = args.checkpoint_dir.resolve()
    if not step.is_dir():
        parser.error(f"Checkpoint directory does not exist: {step}. Use the path printed by 'Saved checkpoint'.")
    if not (step / "params").is_dir():
        parser.error(f"Missing params/ in {step}. Point --checkpoint-dir to the step containing params/ and assets/.")
    metadata_path = step / "assets" / "softskill.json"
    if metadata_path.is_file():
        trained = json.loads(metadata_path.read_text())["action_horizon"]
        if args.action_horizon is not None and args.action_horizon != trained:
            parser.error(f"This checkpoint uses --action-horizon {trained}")
        args.action_horizon = trained
    elif args.action_horizon is None:
        args.action_horizon = 32
    if args.action_horizon < 1:
        parser.error("--action-horizon must be positive")
    try:
        stats = load_stats(step, args.repo_id)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.tokenizer.is_file():
        parser.error(f"Missing {args.tokenizer}. Pass --tokenizer PATH to select a local PaliGemma tokenizer.")
    if jax.default_backend() != "gpu":
        parser.error(
            "Inference requires an NVIDIA GPU. Run bash inference/install_server.sh and verify the driver."
        )
    logging.info("Loading %s on %s", step, jax.devices())
    policy = Policy(step, args.action_horizon, stats, args.tokenizer)
    metadata = dict(action_horizon=args.action_horizon, gesture_action_mode="gesture_continuous")
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
