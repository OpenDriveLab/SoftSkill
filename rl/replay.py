"""One replay per stage. Keep stage endpoints in control frames even with stride-two storage."""

import numpy as np

CHUNK = 16
STRIDE = 2
SHAPES = {
    "z": (2048,),
    "state": (32,),
    "action": (CHUNK, 32),
    "a_ref": (CHUNK, 32),
    "to_end": (),
    "next_offset": (),
    "intervened": (),
    "terminal_reward": (),
}


def chunks(commands, corrections):
    """Build chunks without crossing a stage boundary. Mask padding again at sampling."""
    n = len(commands)
    starts = np.arange(0, n, STRIDE)
    index = starts[:, None] + np.arange(CHUNK)
    valid = index < n
    index = index.clip(max=n - 1)
    return commands[index], (corrections[index] & valid).any(axis=1), n - 1 - starts


def clip_arrays(rows, remaining, corrected, success):
    data = {
        key: np.stack([r[key] for r in rows]).astype(np.float32) for key in ("z", "state", "action", "a_ref")
    }
    return dict(
        **data,
        intervened=corrected,
        to_end=remaining,
        next_offset=np.minimum(CHUNK // STRIDE, np.arange(len(rows))[::-1]),
        terminal_reward=np.full(len(rows), float(success), np.float32),
    )


def validate(clip):
    n = len(clip["z"])
    for key, shape in SHAPES.items():
        a = clip[key]
        if not n or a.shape != (n, *shape) or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key} in replay clip")
    for key in ("intervened", "terminal_reward"):
        if not np.isin(clip[key], [0, 1]).all():
            raise ValueError(f"Expected binary {key}")
    offset, left = clip["next_offset"], clip["to_end"]
    if (
        offset.dtype.kind not in "iu"
        or left.dtype.kind not in "iu"
        or np.any(left < 0)
        or np.any(offset < 0)
        or np.any(offset >= n - np.arange(n))
        or np.any((left >= CHUNK) & (offset == 0))
        or np.any(np.diff(left) >= 0)
        or left[-1] >= STRIDE
        or np.ptp(clip["terminal_reward"])
    ):
        raise ValueError("Invalid stage endpoints or successors")


def replay_clips(path, count):
    """Read labelled clips from a SoftSkill online run."""

    def read(key):
        return np.load(path / f"{key}.npy", mmap_mode="r", allow_pickle=False)

    lengths = read("clip_lengths")
    success = read("clip_success")
    stages = read("clip_segment_index")
    data = {key: read(key) for key in SHAPES}
    if any(len(x) != lengths.sum() for x in data.values()):
        raise ValueError("Clip lengths disagree with buffer arrays")
    start = 0
    for stage, n, label in zip(stages, lengths, success, strict=True):
        if not isinstance(stage, np.integer) or not 1 <= stage <= count or n < 1:
            raise ValueError("Invalid or unassigned segment in buffer")
        clip = {key: x[start : start + n] for key, x in data.items()}
        validate(clip)
        if label != clip["terminal_reward"][0]:
            raise ValueError("Outcome differs from terminal reward")
        yield int(stage), clip
        start += n
