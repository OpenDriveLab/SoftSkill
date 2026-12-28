"""One connection represents one robot episode. Outcome labels never advance phases."""

from collections import deque

import jax
import jax.numpy as jnp
import numpy as np

from rl.replay import CHUNK, STRIDE, clip_arrays


class Progress:
    def __init__(self, count):
        self.count = count
        self.phase = 0
        self.candidate = None

    @property
    def stage(self):
        return (self.phase + 1) // 2 if self.phase % 2 else None

    @property
    def instruction(self):
        return min(self.phase // 2, self.count - 1)

    def advance(self, prediction):
        # Match accepted_phases in training. Adjacent critical intervals need no gap.
        if prediction == self.candidate and self.phase < prediction <= min(
            2 * self.count, self.phase + 1 + self.phase % 2
        ):
            self.phase = prediction
        self.candidate = prediction


class Episode:
    def __init__(self, frozen, run, online):
        self.frozen, self.run, self.online = frozen, run, online
        self.progress = Progress(len(run.prompts))
        self.history = deque(maxlen=frozen.stage.window)
        self.residual = None
        self.seen = set()
        self.pending = []
        self.pending_stage = None
        self.finished = False

    def query(self, obs):
        if self.finished:
            raise ValueError("Episode already ended")
        progress = self.progress
        old_phase, instruction = progress.phase, progress.instruction
        row = self.frozen.encode(obs, self.run.prompts[instruction])
        self.history.appendleft(row)
        progress.advance(self.frozen.phase(self.history))
        if old_phase != progress.phase:
            self.residual = None
        prompt = self.run.prompts[progress.instruction]
        if instruction != progress.instruction:
            # The prediction just changed the instruction. Never execute the old prompt's chunk.
            row = self.frozen.encode(obs, prompt)
        stage = progress.stage
        action = row["a_ref"]
        actor = None
        if stage:
            self.seen.add(stage)
            actor = self.run.actor(stage)
        if actor is not None:
            cfg = self.run.config
            inputs = [jnp.asarray(row[k])[None] for k in ("z", "state", "a_ref")]
            if self.online:
                self.frozen.rng, key = jax.random.split(self.frozen.rng)
                mu = self.run.sample(actor, key, *inputs)
            else:
                mu = self.run.mean(actor, *inputs)
            residual = mu[0] - action
            if cfg.actor_residual_ema and self.residual is not None:
                decay = cfg.actor_residual_ema
                residual = decay * self.residual + (1 - decay) * residual
            self.residual = residual
            refined = action + cfg.actor_delta_scale * residual
            action = np.asarray(
                action + jnp.clip(refined - action, -cfg.max_action_delta, cfg.max_action_delta)
            )
        return dict(
            actions=self.frozen.absolute(row, action),
            phase=progress.phase,
            prompt=prompt,
            actor=actor is not None,
        )

    def request(self, msg):
        if self.online:
            self.online.check()
        op = msg["op"]
        if op == "query":
            return self.query(msg["obs"])
        if op == "end":
            self.finished = True
            return {"ok": True}
        stage = msg["stage"]
        if not self.finished or not self.online or stage not in self.seen:
            raise ValueError("Expected a recorded, unlabelled critical stage in an ended training episode")
        if op == "row":
            if self.pending_stage not in (None, stage) or len(self.pending) >= 3000:
                raise ValueError("Invalid clip length or mixed stages")
            commands = np.asarray(msg["commands"])
            if commands.shape != (CHUNK, 7) or not np.isfinite(commands).all():
                raise ValueError("Invalid executed actions")
            row = self.frozen.encode(msg["obs"], self.run.prompts[stage - 1], commands)
            self.pending_stage = stage
            self.pending.append((row, bool(msg["corrected"])))
        elif op == "label":
            n = msg["frames"]
            if (
                stage != self.pending_stage
                or type(msg["success"]) is not bool
                or len(self.pending) != len(range(0, n, STRIDE))
            ):
                raise ValueError("Incomplete clip or unclear outcome")
            rows, flags = zip(*self.pending, strict=True)
            clip = clip_arrays(rows, n - 1 - np.arange(0, n, STRIDE), np.asarray(flags), msg["success"])
            self.online.submit(stage, clip)
            self.seen.remove(stage)
            self.pending.clear()
            self.pending_stage = None
        else:
            raise ValueError("Unknown episode operation")
        return {"ok": True}
