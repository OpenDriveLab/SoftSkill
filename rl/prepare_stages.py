"""Convert reviewed, episode-local frame intervals into stage predictor targets."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


def episode_lengths(data_dir):
    """Use LeRobot episode IDs or the recording order used by dataset/convert.py."""
    metadata = data_dir / "meta" / "episodes.jsonl"
    if metadata.is_file():
        episodes = [json.loads(line) for line in metadata.read_text().splitlines() if line.strip()]
        lengths = {row["episode_index"]: row["length"] for row in episodes}
        if len(lengths) != len(episodes):
            raise ValueError(f"Duplicate episode index in {metadata}")
        return lengths

    # The published dataset combines pose and joints in one CSV. Local IK writes a separate CSV.
    files = sorted(
        p for p in data_dir.glob("recording_*.csv") if re.fullmatch(r"recording_\d+_joint.csv", p.name)
    )
    if not files:
        files = sorted(
            p for p in data_dir.glob("recording_*.csv") if re.fullmatch(r"recording_\d+.csv", p.name)
        )
    if not files:
        raise ValueError(f"No LeRobot metadata or recording CSVs in {data_dir}")
    lengths = {}
    for index, path in enumerate(files):
        with path.open(newline="") as stream:
            lengths[index] = sum(1 for _ in csv.DictReader(stream))
    return lengths


def phase_targets(length, spans, ramp=3):
    """Adapted from OpenPI RLT phase_targets_stages. Both ends of each span are inclusive."""
    if not spans or ramp < 0:
        raise ValueError("Expected at least one span and a nonnegative ramp")
    previous = -1
    for begin, end in spans:
        if type(begin) is not int or type(end) is not int or not previous < begin <= end < length:
            raise ValueError(f"Invalid or overlapping interval [{begin}, {end}] for {length} frames")
        previous = end

    boundaries = np.array([i for begin, end in spans for i in (begin, end + 1)], dtype=np.int64)
    frames = np.arange(length)
    # A direct transition has two identical boundaries. It skips the intervening class.
    phase = np.searchsorted(boundaries, frames, side="right")
    if ramp == 0:
        return phase, np.eye(len(boundaries) + 1, dtype=np.float32)[phase]
    delta = (frames[:, None] - boundaries).astype(np.float32)
    entered = np.clip(delta / (2 * ramp) + 0.5, 0.0, 1.0)
    targets = np.concatenate([1 - entered[:, :1], entered[:, :-1] - entered[:, 1:], entered[:, -1:]], axis=1)
    return phase, targets


def prepare(annotations, lengths, ramp=3):
    tags = annotations["tags"]
    clips = annotations["clips"]
    if not isinstance(tags, list) or not tags or not all(isinstance(t, str) and t.strip() for t in tags):
        raise ValueError("Expected an ordered list of stage names in tags")
    if len(set(tags)) != len(tags) or not isinstance(clips, dict):
        raise ValueError("Expected unique tags and an episode-to-interval mapping in clips")

    episodes, offsets, phases, targets = [], [0], [], []
    for key in sorted(clips, key=int):
        episode = int(key)
        if str(episode) != key or episode < 0 or episode not in lengths:
            raise ValueError(f"Unknown episode {key}. Check dataset order and annotation version.")
        rows = clips[key]
        if rows == []:
            continue
        if [row["tag"] for row in rows] != tags:
            raise ValueError(f"Episode {key} must contain each stage once, in tags order")
        spans = [(row["begin_id"], row["end_id"]) for row in rows]
        try:
            phase, target = phase_targets(lengths[episode], spans, ramp)
        except ValueError as exc:
            raise ValueError(f"Episode {key}: {exc}") from exc
        episodes.append(episode)
        offsets.append(offsets[-1] + len(phase))
        phases.append(phase)
        targets.append(target)

    if not episodes:
        raise ValueError("No annotated episodes")
    return {
        "tags": np.asarray(tags),
        "episode_index": np.asarray(episodes),
        "offsets": np.asarray(offsets),
        "phase": np.concatenate(phases),
        "targets": np.concatenate(targets),
        "ramp": np.asarray(ramp),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Recording folder or LeRobot v2.1 root")
    parser.add_argument("--annotations", type=Path, help="Defaults to annotations.json in the data directory")
    parser.add_argument("--output", type=Path, required=True, help="New .npz file")
    parser.add_argument(
        "--ramp", type=int, default=3, help="Boundary smoothing radius in frames (0 for hard labels)"
    )
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    path = args.annotations or args.data_dir / "annotations.json"
    try:
        lengths = episode_lengths(args.data_dir)
        result = prepare(json.loads(path.read_text(encoding="utf-8")), lengths, args.ramp)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **result)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    frames, classes = result["targets"].shape
    print(
        f"{len(result['episode_index'])}/{len(lengths)} episodes labeled | {frames} frames | "
        f"{classes} phases | {args.output}"
    )


if __name__ == "__main__":
    main()
