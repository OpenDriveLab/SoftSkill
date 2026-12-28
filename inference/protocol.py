"""Encode live robot observations and receive action sequences from the policy server."""

import sys
from pathlib import Path

import cv2
import numpy as np
from websockets.sync.client import connect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/openpi"))

from openpi_client import image_tools, msgpack_numpy


def observation(joints, gesture, front, wrist, prompt):
    def rgb(frame):
        return image_tools.resize_with_pad(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 224, 224)

    state = np.array([*joints, gesture], dtype=np.float32)
    if state.shape != (7,) or not np.isfinite(state).all():
        raise ValueError("Expected six finite joint angles and one gesture")
    return {
        "observation/state": state,
        "observation/front_image": rgb(front),
        "observation/wrist_image": rgb(wrist),
        "prompt": prompt,
    }


def predict(socket, obs, timeout=180):
    socket.send(msgpack_numpy.packb(obs))
    reply = socket.recv(timeout=timeout)
    if isinstance(reply, str):
        raise RuntimeError(reply)
    actions = np.asarray(msgpack_numpy.unpackb(reply)["actions"], dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 7 or not actions.size or not np.isfinite(actions).all():
        raise ValueError("Expected finite actions of shape (horizon, 7)")
    return actions


def connect_policy(host, port, *, rl=None):
    socket = connect(f"ws://{host}:{port}", compression=None, proxy=None, ping_interval=None, close_timeout=2)
    try:
        metadata = msgpack_numpy.unpackb(socket.recv(timeout=10))
        if rl is not None:
            if metadata != dict(protocol="softskill-rl-1", **rl):
                raise ValueError("Check RL server task, prompts, port and --online mode before enabling motion")
        elif metadata.get("protocol") == "softskill-rl-1":
            raise ValueError("Use rl/client.py for a stage-aware server")
        if metadata.get("gesture_action_mode", "gesture_continuous") != "gesture_continuous":
            raise ValueError("Expected a continuous gesture policy")
        return socket
    except Exception:
        socket.close()
        raise
