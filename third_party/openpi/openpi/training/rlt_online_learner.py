# Adapted from the SoftSkill OpenPI RLT fork. See THIRD_PARTY.md.
"""RLT Stage C: the learner half of Algorithm 1 (lines 13-18), running beside the robot.

    for g = 1..G:  sample b ~ B;  train the critic (Eq. 3);  train the policy (Eq. 5)

The update itself is `scripts/train_rlt_ac.train_step`, imported unchanged -- the same separate
actor/critic gradients under complementary parameter filters, the same critic warmup gate with its
optimizer-state rollback, the same Polyak target update. Nothing about a gradient step depends on
whether the batch came from a cache or from a robot two seconds ago, and forking it would leave
two places to keep the TD backup correct.

What *is* new is the pacing. "To remain compute and time-efficient during training, we perform the
rollouts and learning asynchronously... We use a high update-to-data ratio of 5, which is essential
in the low-data online regime" (Sec. V). So this runs on its own thread and throttles against the
collector's transition count instead of free-running: at 5 updates per environment step and a query
every half second that is ~10 MLP steps/s, some 3 ms/s of GPU, which does not contend with the VLA
prefix forward the same device is serving.

Freshly trained parameters reach the collector as one snapshot per critical segment. The actor
apply takes the chosen segment's params as an ordinary argument.
"""

import dataclasses
import functools
import json
import logging
import pathlib
import threading
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import openpi.models.model as _model
import openpi.training.sharding as sharding
from openpi.training import rlt_checkpoints as _checkpoints
from openpi.training import train_rlt_ac

logger = logging.getLogger(__name__)


def _load_update_budget_offsets(config, buffer, states: dict[int, object]) -> dict[int, float]:
    """Carry the checkpoint's historical updates outside the current buffer's UTD budget.

    A copied actor can have many training steps but only a small new online buffer. The offset
    lets each newly admitted row fund UTD updates without replaying old rows on every restart.
    Persist it so an interrupted run does not reset the allowance for partially trained rows.
    """
    path = pathlib.Path(config.checkpoint_dir) / "online_update_budget_offsets.json"
    ratio = float(config.updates_per_env_step)
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved.get("version") != 1 or float(saved.get("updates_per_env_step", -1)) != ratio:
            raise ValueError(f"incompatible update budget metadata in {path}")
        prior = saved.get("offsets")
        if not isinstance(prior, dict):
            raise ValueError(f"invalid update budget offsets in {path}")
    else:
        prior = {}
    offsets = {}
    for seg, state in states.items():
        rows = buffer.segment_rows(seg) if config.max_critical_segments > 1 else len(buffer)
        default = max(0.0, float(int(state.step)) - ratio * rows)
        offset = float(prior.get(str(seg), default))
        if not np.isfinite(offset) or offset < 0:
            raise ValueError(f"invalid update budget offset for segment {seg} in {path}")
        offsets[seg] = offset
        logger.info("Segment %d update budget: step=%d, rows=%d, carried_offset=%.1f", seg, int(state.step), rows, offset)
    if set(prior) != {str(seg) for seg in states}:
        payload = {"version": 1, "updates_per_env_step": ratio,
                   "offsets": {str(seg): value for seg, value in offsets.items()}}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(path)
    return offsets


class OnlineLearner:
    """A background thread that trains the actor and critic off the live replay buffer."""

    def __init__(
        self,
        config,
        buffer,
        policy,
        *,
        checkpoint_manager=None,
        resuming: bool = False,
        segment_checkpoints=None,
        segment_resuming=None,
    ):
        self._config = config
        self._buffer = buffer
        self._policy = policy
        self._checkpoint_manager = checkpoint_manager
        self._segment_count = max(1, int(config.max_critical_segments))
        self._checkpoints = segment_checkpoints or {1: checkpoint_manager}
        segment_resuming = segment_resuming or {1: resuming}

        self._mesh = sharding.make_mesh(1)
        self._replicated = jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec())
        self._np_rng = np.random.default_rng(config.seed)
        self._contact_settings = None
        if getattr(config, "segment2_contact_settings", None):
            from openpi.training.rlt_contact import load_settings

            gain = config.segment2_actor_delta_scale
            self._contact_settings = load_settings(
                config.segment2_contact_settings, chunk_size=config.chunk_size,
                gain=config.actor_delta_scale if gain is None else gain, limit=config.max_action_delta,
            )

        init_rng, self._train_rng = jax.random.split(jax.random.key(config.seed))
        ac = config.ac
        self._states = {}
        warm_segments = set(getattr(policy, "pretrained", ()))
        state_sharding = None
        shared_tx = None
        for seg in range(1, self._segment_count + 1):
            segment_rng = init_rng if self._segment_count == 1 else jax.random.fold_in(init_rng, seg)
            state, segment_sharding = train_rlt_ac.init_train_state(ac, segment_rng, self._mesh)
            if state_sharding is None:
                state_sharding = segment_sharding
                shared_tx = state.tx
            manager = self._checkpoints.get(seg)
            if segment_resuming.get(seg, False) and manager is not None:
                state = _checkpoints.restore_state(manager, state, segment_sharding)
                logger.info("Resumed segment %d actor/critic at step %d", seg, int(state.step))
            else:
                params_path = config.ac_params_paths[seg - 1] if config.ac_params_paths else config.ac_params_path
                if params_path is not None:
                    state = self._warm_start(state, params_path)
                    warm_segments.add(seg)
            # `tx` is static TrainState pytree metadata. Each init builds a new Optax chain
            # with distinct function objects, so all segments must use the same instance as
            # the sharding tree passed to the shared jitted step (also after restore).
            state = dataclasses.replace(state, tx=shared_tx)
            self._states[seg] = state
        # Preserve the single-segment API used by existing callers.
        self.state = self._states[1]
        # A partial Stage B run may have no clips for some segments. Only a fitted
        # critic can skip warmup, including on subsequent online resumes.
        # No `donate_argnums=(1,)`, unlike the offline `train_rlt_ac.main`. Donation frees the input
        # train state's buffers, and the collector thread is holding a reference to `params` from a
        # previous publish -- reading it after the next step would hit "Buffer has been deleted or
        # donated" mid-rollout. Offline nothing else reads the state, so donation is free there;
        # here it would trade a correctness hazard for ~14 MB on a 30-tensor MLP.
        def compile_step(settings):
            return jax.jit(
                functools.partial(train_rlt_ac.train_step, settings),
                in_shardings=(self._replicated, state_sharding, self._replicated),
                out_shardings=(state_sharding, self._replicated),
            )

        cold = compile_step(ac)
        warm = compile_step(dataclasses.replace(ac, critic_warmup_steps=0)) if warm_segments else cold
        self._step_fns = {seg: warm if seg in warm_segments else cold for seg in self._states}
        self._stop = threading.Event()
        self.error = None
        self._thread = threading.Thread(target=self._guarded_loop, name="rlt-learner", daemon=True)
        self._save_lock = threading.Lock()
        self._last_saved_steps = {}
        for seg, manager in self._checkpoints.items():
            if manager is not None:
                latest = manager.latest_step()
                self._last_saved_steps[seg] = int(latest) if latest is not None else -1
        self._update_budget_offsets = _load_update_budget_offsets(config, buffer, self._states)
        self.publish()

    def _warm_start(self, state, params_path: str):
        """Load an offline Stage B checkpoint's parameters into the online train state.

        Parameters only. The optimizer moments belong to a cosine schedule that has already decayed
        to `decay_lr`, so carrying them across would apply an end-of-run learning rate to the first
        online data -- exactly when the critic most needs to move.
        """
        params = _model.restore_params(params_path, restore_type=np.ndarray)
        target = state.params.filter(nnx.Param).to_pure_dict()
        expected = {path: leaf.shape for path, leaf in _leaves(target)}
        got = {path: np.shape(leaf) for path, leaf in _leaves(params)}
        if expected != got:
            bad = {k: (expected.get(k), got.get(k)) for k in set(expected) | set(got) if expected.get(k) != got.get(k)}
            raise ValueError(
                f"{params_path} does not match this Stage C actor/critic (mismatched: {bad}). It was most "
                f"likely trained at a different chunk_size -- this config uses C={self._config.chunk_size}, "
                "so retrain with `python scripts/train_rlt_ac.py rlt_pi05_ac_c16 --exp_name=c16`."
            )
        new_params = state.params
        new_params.replace_by_pure_dict(_intify_pytree_keys(params))  # noqa: SLF001
        logger.info("Warm-started the actor/critic from %s", params_path)
        return dataclasses.replace(state, params=new_params)

    # -- lifecycle -------------------------------------------------------------------------------

    def start(self) -> None:
        if self._config.frozen_segments:
            logger.info("Frozen segments %s: actor, critic and optimizers will not update", self._config.frozen_segments)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        # `--collect_only` constructs the learner but never calls `start()`. join() on a Thread
        # that has not been started raises RuntimeError and used to skip `save()` in serve's finally.
        if self._thread.ident is not None:
            self._thread.join()

    @property
    def step(self) -> int:
        return sum(int(state.step) for state in self._states.values())

    def publish(self) -> None:
        params = {seg: state.params for seg, state in self._states.items()}
        self._policy.actor_params_by_segment = params
        self._policy.actor_params = params[1]
        self._policy.learner_steps_by_segment = {seg: int(state.step) for seg, state in self._states.items()}
        self._policy.learner_step = self.step
        self._policy.actor_steps = {i: int(s.opt_state[1][1][0].count) for i, s in self._states.items()}

    # -- the loop --------------------------------------------------------------------------------

    def _guarded_loop(self):
        try:
            self._loop()
        except Exception as exc:
            self.error = exc
            logger.exception("Online learner stopped")

    def _loop(self) -> None:
        config = self._config
        infos: dict[int, list[dict]] = {seg: [] for seg in self._states}
        last_log = time.monotonic()
        per_segment = config.max_critical_segments > 1
        frozen = frozenset(getattr(config, "frozen_segments", ()))
        while not self._stop.is_set():
            updated = False
            for seg in self._states:
                if seg in frozen:
                    continue
                ready = self._buffer.segment_rows(seg) if per_segment else len(self._buffer)
                state = self._states[seg]
                # A mature resumed critic needs no second cold-start buffer fill. Fresh actors
                # still wait for learning_starts rows before their first gradient step.
                if ready == 0 or (ready < config.learning_starts and int(state.step) < config.learning_starts):
                    continue
                pace = ready if per_segment else self._buffer.env_steps
                offset = getattr(self, "_update_budget_offsets", {}).get(seg, 0.0)
                if int(state.step) >= offset + config.updates_per_env_step * max(pace, 1):
                    continue
                batch = self._buffer.sample(
                    config.ac.batch_size,
                    self._np_rng,
                    segment_index=seg if per_segment else None,
                    **({"include_action_valid": True, "recent_fraction": float(self._contact_settings["recent_fraction"])}
                       if seg == 2 and getattr(self, "_contact_settings", None) is not None else {}),
                )
                if seg == 2 and getattr(self, "_contact_settings", None) is not None:
                    batch["contact_settings"] = self._contact_settings
                batch = jax.device_put(jax.tree.map(jnp.asarray, batch), self._replicated)
                with sharding.set_mesh(self._mesh):
                    segment_rng = self._train_rng if not per_segment else jax.random.fold_in(self._train_rng, seg)
                    state, info = self._step_fns[seg](segment_rng, state, batch)
                self._states[seg] = state
                if seg == 1:
                    self.state = state
                infos[seg].append(info)
                updated = True
                if int(state.step) % config.publish_interval == 0:
                    self.publish()
                if self._checkpoints.get(seg) is not None and int(state.step) % config.save_interval == 0:
                    self.save()
            if time.monotonic() - last_log >= 10.0:
                last_log = time.monotonic()
                for seg, segment_infos in infos.items():
                    self._log(seg, segment_infos)
                infos = {seg: [] for seg in self._states}
            if not updated:
                # A new clip often funds fewer steps than publish_interval, or
                # leaves a remainder. Publish the final contact actor when the
                # budget drains instead of waiting for another labeled clip.
                if getattr(self, "_contact_settings", None) is not None and 2 in self._states:
                    published = getattr(self._policy, "learner_steps_by_segment", {}).get(2, -1)
                    if int(self._states[2].step) != published:
                        self.publish()
                self._stop.wait(0.05)
        self.publish()

    def _log(self, seg: int, infos: list[dict]) -> None:
        if not infos:
            return
        reduced = {k: float(np.mean([float(i[k]) for i in infos])) for k in infos[0]}
        stats = self._buffer.stats()
        reduced.update(stats)
        # The measured update-to-data ratio, which is the knob Appendix B actually names.
        pace = self._buffer.segment_rows(seg) if self._segment_count > 1 else stats["env_steps"]
        step = int(self._states[seg].step)
        reduced["utd"] = step / max(pace, 1.0)
        logger.info("Segment %d learner step %d: %s", seg, step, ", ".join(f"{k}={v:.4f}" for k, v in reduced.items()))

    def save_buffer(self) -> None:
        """Write only the online clips. Fast enough to call from a keypress mid-session."""
        with self._save_lock:
            self._buffer.save(self._config.buffer_dir)

    def save(self, *, checkpoint: bool | None = None) -> None:
        """Flush the actor/critic (optional) and the online replay buffer.

        `--collect_only` skips Orbax: there is no trained AC to keep, and that write is what a
        second Ctrl-C used to interrupt before the clips hit disk.
        """
        if checkpoint is None:
            checkpoint = not bool(getattr(self._config, "collect_only", False))
        with self._save_lock:
            if checkpoint:
                pending = {}
                for seg, state in self._states.items():
                    manager = self._checkpoints.get(seg)
                    if manager is None:
                        continue
                    step = int(state.step)
                    # Snapshot the same decision that controls the live policy.
                    status = dict(stage=seg, step=step, actor_ready=self._policy.actor(seg) is not None)
                    if step > self._last_saved_steps.get(seg, -1):
                        _checkpoints.save_state(manager, state, step, actor_status=status)
                        pending[seg] = step
                    elif step == self._last_saved_steps.get(seg):
                        # Replay can reach the threshold before the next gradient update.
                        _checkpoints.save_actor_status(manager.directory / str(step) / "assets", status)
                for seg, step in pending.items():
                    self._checkpoints[seg].wait_until_finished()
                    self._last_saved_steps[seg] = step
            self._buffer.save(self._config.buffer_dir)


def _leaves(tree, prefix: str = "") -> list[tuple[str, object]]:
    """Flatten a pure-dict param tree to (path, leaf), for a readable shape diff."""
    out = []
    for key, value in sorted(tree.items()):
        path = f"{prefix}/{key}" if prefix else str(key)
        out.extend(_leaves(value, path) if isinstance(value, dict) else [(path, value)])
    return out


def _intify_pytree_keys(tree):
    """Recursively convert purely numeric string dict keys to ints."""
    if isinstance(tree, dict):
        return {(int(k) if isinstance(k, str) and k.isdigit() else k): _intify_pytree_keys(v) for k, v in tree.items()}
    return tree
