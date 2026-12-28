"""RLT Stage C: the live replay buffer B of Algorithm 1.

The paper's buffer "aggregates VLA warmup data, online RL rollouts, and optional human
interventions" (Sec. V), and off-policy learning does not care which policy produced a transition.
So this is deliberately the *same* container Stage B already trains on -- a list of labeled clips
in the compacted layout of `data_loader_rlt.compact_clips` -- with two differences:

  * clips arrive while training runs, so everything is behind a lock; and
  * an online row is one policy query rather than one frame, which is what the per-row `stride`
    field records (see `RLTChunkTransitionDataset.__getitem__` for the arithmetic it drives).

Offline caches are preloaded through exactly the Stage B path (`RLCache.load` ->
`check_cache_alignment` -> `load_clips` -> `compact_clips`), which is Algorithm 1's `N_warm`
pre-fill: without it the critic is random on the first rollout and the actor has nothing to climb.

A clip only becomes sampleable when the operator labels it. That is not a convenience -- the
sparse success/failure label is the entire reward signal (Sec. V), so an unlabeled episode has no
target to regress toward and must not be trained on.

Everything is held in RAM and written with whole-array `np.save`. The dataset filesystem is
FUSE-mounted OrangeFS, where random-access writeback costs seconds per batch; see the table in
`docs/rlt_wip.md`.
"""

from collections.abc import Iterable
import dataclasses
import logging
import pathlib
import threading

import numpy as np

import openpi.training.data_loader_rlt as _data_loader_rlt

logger = logging.getLogger("openpi")

# The arrays a clip is made of. Shared with Stage B so a saved buffer can be trained on offline.
# `intervened` is online-only: offline caches lack it and load as all-zero.
FIELDS = (*_data_loader_rlt.COMPACT_FIELDS, "intervened")


def _with_defaults(clip: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if "intervened" not in clip:
        clip = {**clip, "intervened": np.zeros(len(clip["z"]), dtype=np.float32)}
    return clip


@dataclasses.dataclass
class _Episode:
    """An episode being collected.

    Rows are appended by the post-episode ingest pass, `frames` records each one's control-step
    index inside the critical phase, and nothing is admitted to the pool until the operator labels
    the outcome.
    """

    z: list[np.ndarray] = dataclasses.field(default_factory=list)
    state: list[np.ndarray] = dataclasses.field(default_factory=list)
    action: list[np.ndarray] = dataclasses.field(default_factory=list)
    a_ref: list[np.ndarray] = dataclasses.field(default_factory=list)
    frames: list[int] = dataclasses.field(default_factory=list)
    intervened: list[bool] = dataclasses.field(default_factory=list)

    def __len__(self) -> int:
        return len(self.z)


def _clip_arrays(episode: _Episode, *, success: bool, chunk_size: int) -> dict[str, np.ndarray]:
    """Turn a finished episode into one clip, in the same layout `compact_clips` emits.

    `to_end` is in **frames** so it indexes the `chunk_size`-long reward vector directly, while the
    rows it is attached to are `subsample_stride` frames apart; `next_offset` bridges the two and
    is computed from the actual frame numbers, so a row dropped for a stale observation does not
    shift its neighbours' successors.
    """
    frames = np.asarray(episode.frames, dtype=np.int64)
    return {
        "z": np.stack(episode.z).astype(np.float32),
        "state": np.stack(episode.state).astype(np.float32),
        "action": np.stack(episode.action).astype(np.float32),
        "a_ref": np.stack(episode.a_ref).astype(np.float32),
        "to_end": (frames[-1] - frames).astype(np.int64),
        "terminal_reward": np.full(len(frames), float(success), dtype=np.float32),
        "next_offset": _data_loader_rlt.next_offsets(frames, chunk_size),
        "intervened": np.asarray(episode.intervened, dtype=np.float32),
    }


class ReplayBuffer:
    """Labeled clips, optionally sampled by critical segment. Thread-safe: one writer, one reader.

    The collector thread calls `open_episode`/`append`/`close_episode`; the learner thread calls
    `sample`. Both take `_lock`, which is held only for the gather itself (~0.3 ms at batch 512),
    so neither meaningfully blocks the other.
    """

    def __init__(self, chunk_size: int, *, capacity: int = 200_000, segment_count: int = 1):
        self.chunk_size = chunk_size
        self.capacity = capacity
        self.segment_count = segment_count
        if segment_count < 1:
            raise ValueError("segment_count must be at least 1")
        self._segment_capacity = max(1, capacity // segment_count)
        self._lock = threading.Lock()
        self._clips: list[dict[str, np.ndarray]] = []
        self._success: list[bool] = []
        self._online: list[bool] = []
        # False for online clips the operator steered (keyboard nudges or a forced VLA episode),
        # so the success rate of the policy alone can be read apart from the assisted one.
        self._autonomous: list[bool] = []
        # True when the episode ran under the VLA (`force_vla` / `--collect_only`), not the actor.
        self._vla: list[bool] = []
        # 1..N for online critical segments (openbook 3-phase); 0 = offline preload / unknown.
        self._segment_index: list[int] = []
        # Per online clip: keyboard ticks while keys held (client ``nudges``) and ticks with
        # non-zero human_dq (includes nudge release tail). -1 = unknown.
        self._nudge_key_steps: list[int] = []
        self._human_control_steps: list[int] = []
        # The flat view the learner samples from, rebuilt whenever a clip is added or evicted.
        self._flat: dict[str, np.ndarray] | None = None
        self._episode: _Episode | None = None
        self.env_steps = 0  # rows collected online; the denominator of the UTD ratio

    # -- collector side --------------------------------------------------------------------------

    def open_episode(self) -> None:
        with self._lock:
            if self._episode is not None and len(self._episode):
                logger.warning("opening an episode over %d unlabeled rows; discarding them", len(self._episode))
            self._episode = _Episode()

    def append_rows(
        self,
        frames: np.ndarray,
        z: np.ndarray,
        state: np.ndarray,
        action: np.ndarray,
        a_ref: np.ndarray,
        intervened: np.ndarray | None = None,
    ) -> int:
        """Store a batch of subsampled transition rows. Returns the episode's row count.

        `frames` is each row's control-step index inside the critical phase; it is what makes the
        chunk arithmetic exact when rows are `subsample_stride` apart rather than adjacent.
        `intervened` marks rows whose action chunk contains an operator correction.
        """
        if intervened is None:
            intervened = np.zeros(len(frames), dtype=bool)
        with self._lock:
            if self._episode is None:
                return 0
            self._episode.frames.extend(int(f) for f in frames)
            self._episode.intervened.extend(bool(x) for x in intervened)
            self._episode.z.extend(np.asarray(z, dtype=np.float32))
            self._episode.state.extend(np.asarray(state, dtype=np.float32))
            self._episode.action.extend(np.asarray(action, dtype=np.float32))
            self._episode.a_ref.extend(np.asarray(a_ref, dtype=np.float32))
            self.env_steps += len(frames)
            return len(self._episode)

    def close_episode(
        self,
        success: bool | None,
        *,
        autonomous: bool = True,
        vla: bool = False,
        segment_index: int = 1,
        nudge_key_steps: int | None = None,
        human_control_steps: int | None = None,
    ) -> int:
        """Label the open episode and admit it to the pool. `success=None` discards it.

        Returns the number of rows admitted. A single-row episode is dropped: its only transition
        would be terminal with the reward at frame 0, which teaches the critic nothing about the
        approach and is almost always a mis-key rather than a real outcome.
        """
        with self._lock:
            episode, self._episode = self._episode, None
            if episode is None or success is None or len(episode) < 2:
                if episode is not None and len(episode):
                    logger.info("discarding %d unlabeled/short rows", len(episode))
                return 0
            self._clips.append(_clip_arrays(episode, success=success, chunk_size=self.chunk_size))
            self._success.append(success)
            self._online.append(True)
            self._autonomous.append(autonomous)
            self._vla.append(vla)
            self._segment_index.append(int(segment_index))
            self._nudge_key_steps.append(
                int(nudge_key_steps) if nudge_key_steps is not None else -1
            )
            self._human_control_steps.append(
                int(human_control_steps) if human_control_steps is not None else -1
            )
            self._evict_locked()
            self._flat = None
            return len(episode)

    def relabel_last(self, success: bool) -> dict:
        """Change the most recently admitted online clip's outcome.

        Used when the operator hits `d` on a success (or the reverse). The critic's sparse reward
        is `terminal_reward` on that clip, so both the flag and the array have to move together,
        and `_flat` has to be rebuilt or the learner keeps sampling the old label.
        """
        with self._lock:
            for i in range(len(self._clips) - 1, -1, -1):
                if not self._online[i]:
                    continue
                was = bool(self._success[i])
                rows = int(len(self._clips[i]["z"]))
                if was == bool(success):
                    return {"ok": True, "changed": False, "success": bool(success), "rows": rows}
                self._success[i] = bool(success)
                self._clips[i]["terminal_reward"][:] = float(success)
                self._flat = None
                return {"ok": True, "changed": True, "was": was, "success": bool(success), "rows": rows}
            return {"ok": False, "error": "no online clip to relabel"}

    # -- preload ---------------------------------------------------------------------------------

    def preload(self, sources: Iterable) -> None:
        """Pre-fill from the Stage A.5 caches, i.e. Algorithm 1's N_warm warmup data.

        Exactly the path `create_rlt_data_loader` takes, so the offline and online halves of the
        pool are byte-comparable. One cache is live at a time: the full teleop cache alone
        is ~1.8 GB, and only its clip rows survive.
        """
        for source in sources:
            if not _data_loader_rlt.source_ready(source):
                if getattr(source, "required", True):
                    raise FileNotFoundError(f"preload source {source.cache_dir} is not ready")
                logger.warning("  skipping missing optional preload %s", source.cache_dir)
                continue
            parts, success, n_frames = _data_loader_rlt.load_source_clips(source, self.chunk_size)
            with self._lock:
                self._clips.extend(_with_defaults(part) for part in parts)
                self._success.extend(success)
                self._online.extend([False] * len(parts))
                self._autonomous.extend([False] * len(parts))
                self._vla.extend([False] * len(parts))
                self._segment_index.extend([0] * len(parts))
                self._nudge_key_steps.extend([-1] * len(parts))
                self._human_control_steps.extend([-1] * len(parts))
                self._flat = None
            logger.info(
                "  preloaded %s: %d %r clips (%d success / %d fail) -> %d transitions of %d cached frames",
                source.cache_dir,
                len(parts),
                getattr(source, "clip_tag", ""),
                sum(success),
                len(success) - sum(success),
                sum(len(part["z"]) for part in parts),
                n_frames,
            )

    # -- learner side ----------------------------------------------------------------------------

    def __len__(self) -> int:
        with self._lock:
            return sum(len(clip["z"]) for clip in self._clips)

    def segment_rows(self, segment_index: int) -> int:
        """Admitted transitions whose clip was labeled as this critical segment."""
        with self._lock:
            return sum(
                len(clip["z"])
                for clip, seg in zip(self._clips, self._segment_index, strict=True)
                if int(seg) == int(segment_index)
            )

    def trainable_rows(self, min_segment_rows: int) -> int:
        """Rows the learner may sample once each segment is gated on its own count.

        Offline preload (`segment_index` 0) is always included. An online segment contributes
        only after it has at least `min_segment_rows` transitions of its own.
        """
        with self._lock:
            return int(self._eligible_indices_locked(min_segment_rows).size)

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        min_segment_rows: int | None = None,
        segment_index: int | None = None,
        include_action_valid: bool = False,
        recent_fraction: float = 0.,
    ) -> dict[str, np.ndarray]:
        """A uniform batch of chunk transitions, in the layout `train_rlt_ac.train_step` expects.

        The per-sample arithmetic is `RLTChunkTransitionDataset.__getitem__`, vectorized: the
        dataset class stays the definition of a transition and this stays a gather.

        `segment_index` restricts the pool to exactly one online critical segment. It excludes
        offline preload (segment 0), whose phase is unknown. Successor rows stay in the same clip.
        `min_segment_rows` sets the shared-model eligibility gate.
        """
        if not 0 <= recent_fraction <= 1 or (recent_fraction and segment_index is None):
            raise ValueError("recent replay requires a segment and fraction in [0,1]")
        with self._lock:
            flat = self._flatten_locked()
            if flat is None:
                raise ValueError("replay buffer is empty")
            if segment_index is not None:
                if segment_index < 1:
                    raise ValueError("segment_index must be a positive critical segment number")
                pool = self._segment_indices_locked(segment_index)
                if pool.size == 0:
                    raise ValueError(f"replay buffer has no rows for segment {segment_index}")
                index = pool[rng.integers(0, pool.size, size=batch_size)]
                if recent_fraction:
                    parts, offset = [], 0
                    for clip, segment in zip(self._clips, self._segment_index, strict=True):
                        size = len(clip["z"])
                        if int(segment) == segment_index:
                            parts.append(np.arange(offset, offset + size, dtype=np.int64))
                        offset += size
                    recent = np.concatenate(parts[-5:])
                    count = int(round(batch_size * recent_fraction))
                    index[:count] = recent[rng.integers(len(recent), size=count)]
                    rng.shuffle(index)
            elif min_segment_rows is not None and min_segment_rows > 0:
                pool = self._eligible_indices_locked(min_segment_rows)
                if pool.size == 0:
                    raise ValueError("replay buffer has no segment past the per-segment threshold")
                index = pool[rng.integers(0, pool.size, size=batch_size)]
            else:
                index = rng.integers(0, flat["z"].shape[0], size=batch_size)

            c = self.chunk_size
            to_end = flat["to_end"][index]
            next_index = index + flat["next_offset"][index]
            done = to_end < c

            reward = np.zeros((batch_size, c), dtype=np.float32)
            # Sparse terminal reward: +1 on the last frame of a success clip, nothing on a fail.
            # `np.where` rather than a mask index so the out-of-range `to_end` of non-terminal rows
            # is never used as a column.
            rows = np.flatnonzero(done)
            reward[rows, to_end[rows]] = flat["terminal_reward"][index][rows]

            action = flat["action"][index]
            a_ref = flat["a_ref"][index]
            # The client repeats the last command to fill a chunk that runs past the critical
            # phase. Those steps were never executed. Put `a_ref` there so the critic's action
            # is the reference continuation, not a hold. `0..to_end` stays what the robot did,
            # and the terminal reward still lands on `to_end`.
            past = np.arange(c)[None, :] > to_end[:, None]
            action = np.where(past[..., None], a_ref, action)

            result = {
                "z": flat["z"][index],
                "state": flat["state"][index],
                "action": action,
                "a_ref": a_ref,
                "z_next": flat["z"][next_index],
                "state_next": flat["state"][next_index],
                "a_ref_next": flat["a_ref"][next_index],
                "reward": reward,
                "done": done,
                "intervened": flat["intervened"][index],
            }
            if include_action_valid:
                result["contact_valid"] = (~past).astype(np.float32)
                result["contact_success"] = (flat["terminal_reward"][index] > 0).astype(np.float32)
            return result

    def _segment_indices_locked(self, segment_index: int) -> np.ndarray:
        parts: list[np.ndarray] = []
        offset = 0
        for clip, seg in zip(self._clips, self._segment_index, strict=True):
            n = len(clip["z"])
            if int(seg) == segment_index:
                parts.append(np.arange(offset, offset + n, dtype=np.int64))
            offset += n
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

    def _eligible_indices_locked(self, min_rows: int) -> np.ndarray:
        counts: dict[int, int] = {}
        for clip, seg in zip(self._clips, self._segment_index, strict=True):
            counts[int(seg)] = counts.get(int(seg), 0) + len(clip["z"])
        eligible = {seg for seg, n in counts.items() if seg < 1 or n >= min_rows}
        parts: list[np.ndarray] = []
        offset = 0
        for clip, seg in zip(self._clips, self._segment_index, strict=True):
            n = len(clip["z"])
            if int(seg) in eligible:
                parts.append(np.arange(offset, offset + n, dtype=np.int64))
            offset += n
        if not parts:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate(parts)

    def _segment_breakdown_locked(self) -> dict[str, dict[str, float]]:
        """Per-segment online clip counts (excludes offline preload, segment_index==0)."""
        buckets: dict[int, dict[str, float]] = {}
        for clip, success, online, seg in zip(
            self._clips,
            self._success,
            self._online,
            self._segment_index,
            strict=True,
        ):
            if not online or seg < 1:
                continue
            b = buckets.setdefault(
                int(seg),
                {"clips": 0.0, "transitions": 0.0, "success_clips": 0.0, "fail_clips": 0.0},
            )
            b["clips"] += 1.0
            b["transitions"] += float(len(clip["z"]))
            if success:
                b["success_clips"] += 1.0
            else:
                b["fail_clips"] += 1.0
        return {str(k): v for k, v in sorted(buckets.items())}

    def stats(self) -> dict[str, float]:
        with self._lock:
            online = [s for s, o in zip(self._success, self._online, strict=True) if o]
            auto = [
                s for s, o, a in zip(self._success, self._online, self._autonomous, strict=True) if o and a
            ]
            vla = [s for s, o, v in zip(self._success, self._online, self._vla, strict=True) if o and v]
            return {
                "buffer_transitions": float(sum(len(clip["z"]) for clip in self._clips)),
                "buffer_clips": float(len(self._clips)),
                "online_clips": float(len(online)),
                "online_success_rate": float(np.mean(online)) if online else 0.0,
                "online_auto_clips": float(len(auto)),
                "online_auto_success_rate": float(np.mean(auto)) if auto else 0.0,
                "online_vla_clips": float(len(vla)),
                "online_vla_success_rate": float(np.mean(vla)) if vla else 0.0,
                "intervened_rows": float(sum(clip["intervened"].sum() for clip in self._clips)),
                "env_steps": float(self.env_steps),
            }

    def segment_breakdown(self) -> dict[str, dict[str, float]]:
        """Online clips grouped by handover segment index (1=first critical span, etc.)."""
        with self._lock:
            return self._segment_breakdown_locked()

    # -- persistence -----------------------------------------------------------------------------

    def save(self, directory: str | pathlib.Path) -> None:
        """Write the online clips as flat arrays plus their boundaries.

        Only the online half: the offline caches are already on disk and reloading them from
        `preload` is both cheaper and less likely to go stale. Whole arrays, one sequential
        `np.save` each -- never memmapped, see the module docstring.
        """
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with self._lock:
            clips = [clip for clip, online in zip(self._clips, self._online, strict=True) if online]
            success = [s for s, online in zip(self._success, self._online, strict=True) if online]
            autonomous = [a for a, online in zip(self._autonomous, self._online, strict=True) if online]
            vla = [v for v, online in zip(self._vla, self._online, strict=True) if online]
            segments = [s for s, online in zip(self._segment_index, self._online, strict=True) if online]
            nudge_steps = [n for n, online in zip(self._nudge_key_steps, self._online, strict=True) if online]
            human_steps = [h for h, online in zip(self._human_control_steps, self._online, strict=True) if online]
        if not clips:
            logger.info("No online clips to write to %s", directory)
            return
        lengths = np.asarray([len(clip["z"]) for clip in clips], dtype=np.int64)
        for name in FIELDS:
            np.save(directory / f"{name}.npy", np.concatenate([clip[name] for clip in clips]))
        np.save(directory / "clip_lengths.npy", lengths)
        np.save(directory / "clip_success.npy", np.asarray(success, dtype=np.bool_))
        np.save(directory / "clip_autonomous.npy", np.asarray(autonomous, dtype=np.bool_))
        np.save(directory / "clip_vla.npy", np.asarray(vla, dtype=np.bool_))
        np.save(directory / "clip_segment_index.npy", np.asarray(segments, dtype=np.int32))
        np.save(directory / "clip_nudge_key_steps.npy", np.asarray(nudge_steps, dtype=np.int32))
        np.save(directory / "clip_human_control_steps.npy", np.asarray(human_steps, dtype=np.int32))
        logger.info("Wrote %d online clips (%d rows) to %s", len(clips), int(lengths.sum()), directory)

    def load(self, directory: str | pathlib.Path) -> int:
        """Restore online clips with the stage and intervention labels written by save()."""
        directory = pathlib.Path(directory)
        if not (directory / "clip_lengths.npy").exists():
            return 0
        arrays = {name: np.load(directory / f"{name}.npy") for name in FIELDS}
        lengths = np.load(directory / "clip_lengths.npy")
        success = np.load(directory / "clip_success.npy")
        autonomous = np.load(directory / "clip_autonomous.npy")
        vla = np.load(directory / "clip_vla.npy")
        segments = np.load(directory / "clip_segment_index.npy")
        nudge_steps = np.load(directory / "clip_nudge_key_steps.npy")
        human_steps = np.load(directory / "clip_human_control_steps.npy")
        if segments.dtype.kind not in "iu" or np.any((segments < 1) | (segments > self.segment_count)):
            raise ValueError(f"Expected replay segment IDs in [1, {self.segment_count}]")
        bounds = np.concatenate([[0], np.cumsum(lengths)])
        restored_rows = 0
        with self._lock:
            for i, ok in enumerate(success):
                lo, hi = int(bounds[i]), int(bounds[i + 1])
                self._clips.append({name: array[lo:hi] for name, array in arrays.items()})
                self._success.append(bool(ok))
                self._online.append(True)
                self._autonomous.append(bool(autonomous[i]))
                self._vla.append(bool(vla[i]))
                self._segment_index.append(int(segments[i]))
                self._nudge_key_steps.append(int(nudge_steps[i]))
                self._human_control_steps.append(int(human_steps[i]))
                restored_rows += hi - lo
            self.env_steps += restored_rows
            self._evict_locked()
            self._flat = None
        logger.info("Restored %d online rows from %s", restored_rows, directory)
        return restored_rows

    # -- internals (caller holds _lock) ----------------------------------------------------------

    def _evict_locked(self) -> None:
        """Drop whole oldest clips until the pool fits, with independent phase quotas.

        Whole clips, never a suffix: `to_end` and the `next_index` offset are within-clip, so a
        partially evicted clip would bootstrap off another clip's rows.
        """
        dropped = 0
        if self.segment_count == 1:
            total = sum(len(clip["z"]) for clip in self._clips)
            while total > self.capacity and len(self._clips) > 1:
                total -= len(self._clips[0]["z"])
                self._drop_clip_locked(0)
                dropped += 1
        else:
            for seg in range(1, self.segment_count + 1):
                positions = [i for i, value in enumerate(self._segment_index) if value == seg]
                total = sum(len(self._clips[i]["z"]) for i in positions)
                while total > self._segment_capacity and len(positions) > 1:
                    oldest = positions.pop(0)
                    total -= len(self._clips[oldest]["z"])
                    self._drop_clip_locked(oldest)
                    positions = [i for i, value in enumerate(self._segment_index) if value == seg]
                    dropped += 1
        if dropped:
            logger.info("buffer at capacity %d; evicted %d oldest clips", self.capacity, dropped)

    def _drop_clip_locked(self, index: int) -> None:
        self._clips.pop(index)
        self._success.pop(index)
        self._online.pop(index)
        self._autonomous.pop(index)
        self._vla.pop(index)
        self._segment_index.pop(index)
        self._nudge_key_steps.pop(index)
        self._human_control_steps.pop(index)

    def _flatten_locked(self) -> dict[str, np.ndarray] | None:
        """Concatenate the clips once per mutation, so sampling is a plain gather.

        Rebuilt on add/evict rather than maintained incrementally: a session adds a clip every few
        minutes, and a 32k-row concatenate costs ~0.1 s against a step that runs thousands of times
        in between.
        """
        if self._flat is None and self._clips:
            self._flat = {name: np.concatenate([clip[name] for clip in self._clips]) for name in FIELDS}
        return self._flat
