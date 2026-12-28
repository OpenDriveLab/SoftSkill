"""SoftSkill task and directory selection around the original OpenPI online learner."""

import dataclasses
import fcntl
import json
import sys
from contextlib import ExitStack

import jax
import numpy as np

from data_collection.core.config import prompts_for
from rl.inputs import ROOT
from rl.models import actor_critic as ac
from rl.replay import CHUNK, STRIDE

sys.path.insert(0, str(ROOT / "third_party/openpi"))
from openpi.training import replay_buffer_rlt, rlt_checkpoints, rlt_online_learner, sharding, train_rlt_ac


def segment(path, count, number):
    return path if count == 1 else path / f"segment_{number}"


def latest(folder):
    # A temporary Orbax directory can survive an interrupted save.
    steps = [p for p in folder.glob("[0-9]*") if p.name.isdecimal() and (p / "params/_METADATA").is_file()]
    return max(steps, key=lambda p: int(p.name), default=None)


def checkpoints_at(path, count, *, allow_empty=False):
    if not path.is_dir():
        raise ValueError(f"No experiment directory at {path}")
    segments = {p.name for p in path.glob("segment_*") if p.is_dir()}
    expected = {f"segment_{i}" for i in range(1, count + 1)} if count > 1 else set()
    if segments - expected:
        raise ValueError(f"Unexpected segment directories for this task in {path}")
    steps = [latest(segment(path, count, i)) for i in range(1, count + 1)]
    if not any(steps) and not allow_empty:
        raise ValueError(f"No completed Orbax steps in {path}")
    return steps


def saved_actor_ready(step, stage):
    path = step / "assets/actor_status.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}. Use a complete SoftSkill online checkpoint.")
    status = json.loads(path.read_text())
    if (
        not isinstance(status, dict)
        or status.get("stage") != stage
        or status.get("step") != int(step.name)
        or type(status.get("actor_ready")) is not bool
    ):
        raise ValueError(f"Invalid or mismatched actor status in {path}")
    return status["actor_ready"]


def read_run(path, task, *, kind):
    meta = path / "run.json"
    if not meta.is_file():
        raise ValueError(f"Missing {meta}. Select a SoftSkill {kind} run directory.")
    saved = json.loads(meta.read_text())
    if (
        saved.get("version") != 2
        or saved.get("kind") != kind
        or saved.get("task") != task
        or saved.get("prompts") != prompts_for(task)
        or not saved.get("source")
    ):
        raise ValueError(f"Expected a SoftSkill {kind} run for {task} in {path}")
    return saved


def start_run(args, source):
    """Start fresh, initialize from offline pretraining, or reopen an online run."""
    path = args.run_dir.resolve()
    cfg = ac.online_config(args.task, path)
    count = cfg.max_critical_segments
    new_run = args.online and not args.resume
    if new_run and path.exists():
        raise ValueError(f"{path} exists. Choose a new --run-dir or use --resume")
    warm = set()
    steps = []
    thresholds = cfg.segment_warmup_transitions
    if args.pretrained_dir or not new_run:
        folder = args.pretrained_dir.resolve() if args.pretrained_dir else path
        kind = "offline" if args.pretrained_dir else "online"
        saved = read_run(folder, args.task, kind=kind)
        if saved["source"] != source:
            raise ValueError("This run belongs to another frozen policy or stage predictor")
        steps = checkpoints_at(folder, count, allow_empty=kind == "online")
        if args.pretrained_dir:
            if path.is_relative_to(folder):
                raise ValueError("Choose a new --run-dir outside the pretrained experiment")
            warm = {i for i, step in enumerate(steps, 1) if step is not None}
            paths = tuple(str(step / "params") if step else None for step in steps)
            cfg = dataclasses.replace(cfg, ac_params_paths=paths)
        else:
            warm = set(saved["pretrained"])
            thresholds = tuple(saved["thresholds"])
            for key in ("learning_starts", "critic_warmup", "batch_size", "actor_starts"):
                if getattr(args, key) is None:
                    setattr(args, key, saved[key])
            for i, step in enumerate(steps, 1):
                if step is None:
                    continue
                if not (step / "train_state/_METADATA").is_file():
                    raise ValueError(f"Missing optimizer checkpoint in {step}")
                ready = saved_actor_ready(step, i)
                if not args.online and not ready:
                    print(f"Segment {i} | actor not ready at step {step.name} | using π0.5")
                    steps[i - 1] = None
    if args.actor_starts is not None:
        thresholds = (args.actor_starts,) * count
    cfg = dataclasses.replace(
        cfg,
        learning_starts=args.learning_starts or cfg.learning_starts,
        segment_warmup_transitions=thresholds,
        ac=dataclasses.replace(
            cfg.ac,
            batch_size=args.batch_size or cfg.ac.batch_size,
            critic_warmup_steps=cfg.ac.critic_warmup_steps
            if args.critic_warmup is None
            else args.critic_warmup,
        ),
    )
    if new_run:
        path.mkdir(parents=True)
    return Run(cfg, args.task, source, args.online, warm, args.actor_starts, steps)


class Run:
    def __init__(self, cfg, task, source, training, warm, actor_starts, steps):
        self.config, self.task, self.pretrained = cfg, task, warm
        self.prompts = prompts_for(task)
        self.actor_params_by_segment = {}
        self.actor_steps = {}
        self.stack = ExitStack()
        self.buffer = replay_buffer_rlt.ReplayBuffer(CHUNK, segment_count=len(self.prompts))
        self.learner = None
        try:
            if training:
                self.initialize_training(source, actor_starts)
            else:
                self.restore_for_inference(steps)
            model = cfg.ac.model.create(jax.random.key(0))
            self.sample, self.mean, _ = ac._actor_functions(model)
        except BaseException:
            self.stack.close()
            raise

    def initialize_training(self, source, actor_starts):
        cfg = self.config
        path = cfg.checkpoint_dir
        lock = self.stack.enter_context((path / ".writer").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        count = len(self.prompts)
        self.buffer.load(cfg.buffer_dir)
        managers = {
            i: self.stack.enter_context(rlt_checkpoints.manager(segment(path, count, i)))
            for i in range(1, count + 1)
        }
        resume = {i: m.latest_step() is not None for i, m in managers.items()}
        if self.pretrained and not cfg.ac_params_paths and not all(resume[i] for i in self.pretrained):
            raise ValueError("Missing pretrained segment checkpoint")
        self.learner = rlt_online_learner.OnlineLearner(
            cfg, self.buffer, self, segment_checkpoints=managers, segment_resuming=resume
        )
        info = dict(
            version=2,
            kind="online",
            task=self.task,
            prompts=self.prompts,
            source=source,
            pretrained=sorted(self.pretrained),
            batch_size=cfg.ac.batch_size,
            learning_starts=cfg.learning_starts,
            critic_warmup=cfg.ac.critic_warmup_steps,
            actor_starts=actor_starts,
            thresholds=cfg.segment_warmup_transitions,
            model=dataclasses.asdict(cfg.ac.model),
        )
        temp = path / "run.json.tmp"
        temp.write_text(json.dumps(info, indent=2))
        temp.replace(path / "run.json")
        if cfg.ac_params_paths:
            self.learner.save()

    def restore_for_inference(self, steps):
        cfg = self.config
        template = None
        for i, step in enumerate(steps, 1):
            if step is None:
                continue
            if template is None:
                template, layout = train_rlt_ac.init_train_state(
                    cfg.ac, jax.random.key(42), sharding.make_mesh(1)
                )
            with rlt_checkpoints.manager(step.parent, read_only=True) as manager:
                state = rlt_checkpoints.restore_state(manager, template, layout, step=int(step.name))
            self.actor_steps[i] = int(state.opt_state[1][1][0].count)
            self.actor_params_by_segment[i] = state.params
            print(f"Segment {i} | restored {step} | {self.actor_steps[i]} actor updates")

    def actor(self, stage):
        if stage not in self.pretrained:
            if not self.actor_steps.get(stage, 0):
                return None
            if self.learner:
                rows = self.buffer.segment_rows(stage) if len(self.prompts) > 1 else self.buffer.env_steps
                if rows < self.config.segment_warmup_transitions[stage - 1]:
                    return None
                if (
                    self.config.wait_for_publish
                    and self.learner_steps_by_segment[stage]
                    < self.config.ac.critic_warmup_steps + self.config.publish_interval
                ):
                    return None
        return self.actor_params_by_segment.get(stage)

    def close(self):
        try:
            if self.learner:
                self.learner.stop()
                if self.learner.error is None:
                    self.learner.save()
                else:
                    self.learner.save_buffer()
                    raise RuntimeError("Online learner stopped") from self.learner.error
        finally:
            self.stack.close()


class Online:
    def __init__(self, run):
        self.run = run
        self.run.learner.start()

    def check(self):
        if self.run.learner.error is not None:
            raise RuntimeError("Online learner failed") from self.run.learner.error

    def submit(self, number, clip):
        self.check()
        buf = self.run.buffer
        buf.open_episode()
        buf.append_rows(
            np.arange(len(clip["z"])) * STRIDE,
            clip["z"],
            clip["state"],
            clip["action"],
            clip["a_ref"],
            clip["intervened"],
        )
        n = buf.close_episode(
            bool(clip["terminal_reward"][0]),
            autonomous=not clip["intervened"].any(),
            vla=self.run.actor(number) is None,
            segment_index=number,
        )
        if n:
            self.run.learner.save_buffer()
            print(f"Segment {number} | saved {n} transitions")
        return n
