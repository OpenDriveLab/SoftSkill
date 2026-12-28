"""Convert synchronized SoftSkill episodes to local, image-backed LeRobot data."""

import csv
import json
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

COLUMNS = [f"joint{i}" for i in range(1, 7)] + ["gesture"]


def read_episode(path, task=None):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No data in {path}")
    if not set(COLUMNS).issubset(rows[0]):
        raise ValueError(f"Missing joint angles or gesture in {path}. Run data_collection/process.py first.")
    states = np.array([[float(row[k]) for k in COLUMNS] for row in rows], dtype=np.float32)
    if not np.isfinite(states).all() or not np.isin(states[:, 6], [0, 1, 2, 3]).all():
        raise ValueError(f"Expected finite joint angles and gesture IDs 0..3 in {path}")

    prompts = [(row.get("prompt_text") or "").strip() for row in rows]
    if task:
        prompts = [task.strip()] * len(rows)
    elif not all(prompts):
        # Older episodes stored the stage labels in the original pose CSV.
        pose = path.with_name(path.stem.removesuffix("_joint") + ".csv")
        if pose != path and pose.is_file():
            with pose.open(newline="") as stream:
                for i, (row, source) in enumerate(zip(rows, csv.DictReader(stream), strict=True)):
                    if abs(float(row["timestamp_unix_s"]) - float(source["timestamp_unix_s"])) > 1e-3:
                        raise ValueError(f"Pose/joint timestamp mismatch at frame {i} of {path}")
                    if not prompts[i]:
                        prompts[i] = (source.get("prompt_text") or "").strip()
    if not all(prompts):
        raise ValueError(f"Missing prompt_text in {path}. Supply --task for a single instruction.")
    # Predict the next state. Hold the final frame instead of crossing an episode boundary.
    actions = np.concatenate((states[1:], states[-1:]))
    return states, actions, prompts


@contextmanager
def frames(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot read {path}")

        def rgb():
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        yield rgb()
    finally:
        capture.release()


def convert(data_dir, destination, repo_id, task=None):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    episodes = sorted(
        p for p in data_dir.glob("recording_*_joint.csv") if re.fullmatch(r"recording_\d+_joint\.csv", p.name)
    )
    if not episodes:
        # Published episodes combine pose, prompts and joint angles in one CSV.
        episodes = sorted(
            p for p in data_dir.glob("recording_*.csv") if re.fullmatch(r"recording_\d+\.csv", p.name)
        )
    if not episodes:
        raise ValueError(f"No recording CSVs in {data_dir}")
    files = []
    for path in episodes:
        prefix = path.stem.removesuffix("_joint")
        front = data_dir / f"{prefix}_realsense_rgb.mp4"
        wrist = data_dir / f"{prefix}.mp4"
        files.append((path, front, wrist))
    manifest = {
        "repo_id": repo_id,
        "task": task,
        "source": str(data_dir.resolve()),
        "files": {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for group in files for p in group},
    }
    for path, _, _ in files:
        pose = path.with_name(path.stem.removesuffix("_joint") + ".csv")
        if pose != path and pose.is_file():
            manifest["files"][pose.name] = [pose.stat().st_size, pose.stat().st_mtime_ns]
    if destination.exists():
        marker = destination / "softskill.json"
        if marker.is_file() and json.loads(marker.read_text()) == manifest:
            print(f"Reusing {destination}")
            return
        raise FileExistsError(f"Different or incomplete dataset at {destination}. Choose a new --repo-id.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    image = {"dtype": "image", "shape": (480, 640, 3), "names": ["height", "width", "channel"]}
    features = {"front_image": image, "wrist_image": image}
    for key in ("state", "actions"):
        features[key] = {"dtype": "float32", "shape": (7,), "names": COLUMNS}

    # Publish a completed dataset atomically. Interruptions must not poison future runs.
    with TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp) / "dataset"
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            root=root,
            fps=30,
            features=features,
            robot_type="dexhand_gesture_dualcam",
            image_writer_threads=4,
        )
        try:
            for path, front_path, wrist_path in files:
                states, actions, prompts = read_episode(path, task)
                with frames(front_path) as front, frames(wrist_path) as wrist:
                    for state, action, prompt, fixed, hand in zip(
                        states, actions, prompts, front, wrist, strict=True
                    ):
                        dataset.add_frame(
                            {
                                "front_image": fixed,
                                "wrist_image": hand,
                                "state": state,
                                "actions": action,
                                "task": prompt,
                            }
                        )
                dataset.save_episode()
                print(f"{path.name} | {len(states)} frames", flush=True)
        finally:
            dataset.stop_image_writer()
        (root / "softskill.json").write_text(json.dumps(manifest, indent=2))
        root.rename(destination)
