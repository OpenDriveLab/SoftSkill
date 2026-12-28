"""Frozen π0.5, RL token and stage predictor shared by deployment and replay ingestion."""

import hashlib
import json
import sys

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from data_collection.core.config import prompts_for
from rl.inputs import ROOT
from rl.replay import CHUNK

sys.path.insert(0, str(ROOT / "third_party/openpi"))
from openpi import transforms as T
from openpi.models import model
from openpi.policies import softskill
from openpi.shared import nnx_utils, normalize

from rl.models.rl_token import RLTokenConfig
from rl.models.stage_predictor import StageConfig, StagePredictor


def load_metadata(task, token, predictor):
    if (predictor / "selection.json").exists():
        predictor = predictor / str(json.loads((predictor / "selection.json").read_text())["step"])
    meta = json.loads((predictor / "assets/softskill.json").read_text())
    if meta["model"] != "stage_predictor" or meta["task"] != task or meta["prompts"] != prompts_for(task):
        raise ValueError("Stage predictor task or prompt mismatch")
    if meta["action_horizon"] < CHUNK:
        raise ValueError("The RL actor needs a VLA horizon of at least 16")
    if (token.parent.name, token.name) != (meta["token_experiment"], meta["token_step"]):
        raise ValueError("Supply the RL-token step used for stage training")
    stats = token / "assets" / meta["repo_id"]
    saved = json.loads((token / "assets/softskill.json").read_text())
    if saved.get("model") != "rl_token" or any(
        saved.get(k) != meta[k] for k in ("action_horizon", "repo_id")
    ):
        raise ValueError("Token checkpoint and stage predictor metadata disagree")
    digest = hashlib.sha256((token / "params/manifest.ocdbt").read_bytes())
    if meta.get("token_manifest") != digest.hexdigest():
        raise ValueError("RL-token weights changed after stage training")
    digest.update((predictor / "params/manifest.ocdbt").read_bytes())
    digest.update((stats / "norm_stats.json").read_bytes())
    return predictor, meta, stats, digest.hexdigest()


class Frozen:
    def __init__(self, token, predictor, meta, stats, tokenizer):
        config = RLTokenConfig(action_horizon=meta["action_horizon"])
        self.horizon = config.action_horizon
        self.stage = StageConfig(**meta["config"])
        head = StagePredictor(self.stage, nnx.Rngs(42))
        params = nnx.state(head)
        params.replace_by_pure_dict(model.restore_params(predictor / "params"))
        nnx.update(head, params)
        head.eval()
        self.predict = nnx_utils.module_jit(head.__call__)
        net = config.load(model.restore_params(token / "params", dtype=jnp.bfloat16))
        net.eval()
        self.reference = nnx_utils.module_jit(net.reference)
        self.rng = jax.random.key(42)
        norms = normalize.load(stats)
        self.prepare = softskill.inputs(config, norms, tokenizer)
        self.decode = T.compose(
            [T.Unnormalize(norms, use_quantiles=True), T.AbsoluteActions(softskill.JOINT_MASK)]
        )

    def encode(self, obs, prompt, commands=None):
        data = dict(obs, prompt=prompt)
        if commands is not None:
            data["actions"] = np.array(commands, dtype=np.float32, copy=True)
        inputs = self.prepare(data)
        executed = inputs.pop("actions", None)
        committed = np.zeros((1, self.horizon, 32), np.float32)
        delay = 0
        if executed is not None:
            delay = min(4, len(executed))
            committed[0, :delay] = executed[:delay]
        batch = jax.tree.map(lambda a: jnp.asarray(a)[None], inputs)
        self.rng, key = jax.random.split(self.rng)
        z, ref = self.reference(
            key, model.Observation.from_dict(batch), committed, np.array([delay], np.int32)
        )
        row = dict(
            z=np.asarray(z[0]),
            state=np.asarray(inputs["state"], np.float32),
            a_ref=np.asarray(ref[0, :CHUNK]),
        )
        if executed is not None:
            row["action"] = executed.astype(np.float32)
        return row

    def absolute(self, row, action):
        return self.decode(dict(state=row["state"], actions=action))["actions"][:, :7].astype(np.float32)

    def phase(self, history):
        z, state = [], []
        for i in range(self.stage.window):
            row = history[min(i, len(history) - 1)]
            empty = i > 0 and len(history) == 1
            z.append(np.zeros_like(row["z"]) if empty else row["z"])
            state.append(np.zeros_like(row["state"]) if empty else row["state"])
        logits = self.predict(np.array([z]), np.array([state]), np.array([state[0]]))
        return int(jnp.argmax(logits[0]))
