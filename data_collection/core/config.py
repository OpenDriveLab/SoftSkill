"""Hardware-independent task selection and validation."""

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs"
DEFAULT_BAUDRATE = 115200
BUTTONS = {0: "repeat to recover", 1: "RT", 2: "RG (side)", 3: "A"}


def tasks():
    return sorted(
        p.stem
        for p in (CONFIG / "tasks").glob("*.json")
        if p.is_file() and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", p.stem)
    )


def add_task_argument(parser, *, required=True):
    parser.add_argument(
        "--task",
        required=required,
        choices=tasks(),
        metavar="TASK",
        help="Task ID from configs/tasks/<TASK>.json",
    )


def read_task(name):
    if name not in tasks():
        raise ValueError(f"Unknown task {name!r}. Add configs/tasks/<TASK>.json or choose from {tasks()}")
    path = CONFIG / "tasks" / f"{name}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("stages"), list) or not data["stages"]:
        raise ValueError(f"Expected a non-empty stages list in {path}")
    data.setdefault("name", name)
    profile = data.setdefault("gesture_profile", None)
    if profile is not None and (
        not isinstance(profile, str) or Path(profile).name != profile or not profile.endswith(".json")
    ):
        raise ValueError(f"Expected a gesture profile filename or null in {path}")
    for i, stage in enumerate(data["stages"], 1):
        prompt = stage.get("prompt") if isinstance(stage, dict) else None
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Missing prompt at stage {i} of {path}")
        stage["prompt"] = prompt.strip()
        codes = stage.setdefault("observed_gestures", [])
        if not isinstance(codes, list) or not all(type(code) is int and code in BUTTONS for code in codes):
            raise ValueError(f"Invalid gesture IDs at stage {i} of {path}")
    return data


def prompts_for(name):
    return [stage["prompt"] for stage in read_task(name)["stages"]]


def hand_profile(name, task, override=None):
    path = override
    if path is None:
        if task["gesture_profile"] is None:
            return None
        path = CONFIG / "gestures" / task["gesture_profile"]
    source, sequences = read_sequences(path, name)
    expected = {code for stage in task["stages"] for code in stage["observed_gestures"]}
    if missing := expected.difference(sequences):
        raise ValueError(f"{name}: gesture profile missing codes {sorted(missing)}")
    return path, source, sequences


def read_sequences(path, task):
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("sequences"), dict):
        raise ValueError(f"Expected a gesture profile with a sequences object in {path}")
    if data["task"] != task:
        raise ValueError(f"{path} is for {data['task']}, not {task}")
    sequences = {}
    for code, steps in data["sequences"].items():
        if code not in {"0", "1", "2", "3"} or not isinstance(steps, list) or not steps:
            raise ValueError(f"Invalid gesture or empty sequence: {code}")
        actions = []
        for step in steps:
            msg = step["message"]
            if not isinstance(msg, str):
                raise ValueError(f"Expected a serial message string in {path}")
            fields = msg.split(";")
            delay = float(step["seconds"])
            if (
                len(fields) != 20
                or not all(k in ("0", "1") for k in fields[:18])
                or not all(k.isascii() and k.isdecimal() for k in fields[18:])
                or not math.isfinite(delay)
                or delay < 0
            ):
                raise ValueError(f"Invalid control message or delay in {path}, gesture {code}")
            actions.append((msg, delay))
        sequences[int(code)] = actions
    if 0 not in sequences or len(sequences) < 2:
        raise ValueError("Set a recovery sequence and at least one active gesture")
    return data["source"], sequences


def resolve_prompts(args, task):
    if args.prompt is not None:
        items = args.prompt
    elif args.prompts is not None:
        items = args.prompts.split("|")
    elif args.prompts_file is not None:
        items = args.prompts_file.read_text(encoding="utf-8").splitlines()
    else:
        items = [s["prompt"] for s in task["stages"]]
    items = [p.strip() for p in items if p.strip()]
    if not items:
        raise ValueError("Provide at least one non-empty prompt")
    return items
