"""Temporal blending and soft-hand sequencing for a single ROS executor."""

from collections import deque

import numpy as np

# Joint bounds from the bundled Piper URDF, in radians.
LOWER = [-2.618, 0, -2.967, -1.745, -1.22, -2.0944]
UPPER = [2.618, 3.14, 0, 1.745, 1.22, 2.0944]


def joint_target(action, feedback):
    if np.max(np.abs(action[:6] - feedback)) > 0.15:
        raise RuntimeError("Predicted joint target exceeds 0.15 rad from feedback. Stopping.")
    return np.clip(action[:6], LOWER, UPPER).tolist()


class Homing:
    """Ramp all six joint targets to zero together, then verify measured positions."""

    tolerance = 0.01  # rad
    speed = 0.25  # maximum target rate per joint, rad/s

    def __init__(self, joints, now):
        self.start = joints.copy()
        self.distance = float(np.max(np.abs(joints)))
        self.previous = now
        self.settled_since = None

    def step(self, joints, now):
        # A delayed tick must not cause a large jump in the next setpoint.
        dt = min(now - self.previous, 1 / 30)
        self.previous = now
        self.distance = max(0.0, self.distance - self.speed * dt)
        target = np.zeros(6)
        if self.distance:
            target = self.start * (self.distance / np.max(np.abs(self.start)))
        if self.distance or np.max(np.abs(joints)) > self.tolerance:
            self.settled_since = None
        elif self.settled_since is None:
            self.settled_since = now
        elif now - self.settled_since >= 0.3:
            return None
        return joint_target(target, joints)


class ActionBuffer:
    """Blend overlapping chunks, retaining the final action across short gaps."""

    def __init__(self):
        self.queue = deque()
        self.last = None
        self.consumed = 0

    def merge(self, actions, latency_k=2, min_overlap=8):
        new = actions[min(self.consumed, latency_k) :].copy()
        if not len(new):
            return
        old = list(self.queue)
        if not old and self.last is not None:
            old = [self.last]
        if old:
            old.extend([old[-1]] * max(0, min_overlap - len(old)))
            n = min(len(old), len(new))
            weight = np.linspace(1, 0, n, dtype=np.float32)[:, None]
            new[:n] = weight * np.asarray(old[:n]) + (1 - weight) * new[:n]
        self.queue = deque(new)
        self.consumed = 0

    def pop(self):
        if not self.queue:
            return None
        self.last = self.queue.popleft()
        self.consumed += 1
        return self.last


class GestureFilter:
    def __init__(self, allowed):
        self.allowed = allowed
        self.current = 0
        self.candidate = None
        self.count = 0

    def update(self, value):
        code = int(np.clip(np.rint(value), 0, 3))
        if code != self.candidate:
            self.candidate = code
            self.count = 0
        self.count += 1
        if self.count >= 3 and code != self.current and code in self.allowed:
            self.current = code
            return code
        return None


class Hand:
    """Run one gesture at a time. Ramp the first step's two servos as in the lab client."""

    def __init__(self, sender, sequences, worker, baudrate):
        self.worker = worker
        self.write = None
        self.baudrate = baudrate
        self.sender = sender
        self.sequences = sequences
        self.pending = deque()
        self.servos = self.targets(sequences[0][0][0])
        self.due = 0.0

    @staticmethod
    def targets(message):
        return np.array(message.split(";")[-2:], dtype=float)

    def start(self, code, now):
        (first, duration), *rest = self.sequences[code]
        target = self.targets(first)
        # 8N1 frames take ten bits per byte including the start and stop bits.
        rate = min(40, self.baudrate / (10 * (len(first) + 2)))
        steps = max(1, round(duration * rate)) if np.any(target != self.servos) else 1
        prefix = first.rsplit(";", 2)[0]
        self.pending.clear()
        for pair in np.linspace(self.servos, target, steps + 1)[1:]:
            a, b = np.rint(pair).astype(int)
            self.pending.append((f"{prefix};{a};{b}", duration / steps))
        self.pending.extend(rest)
        self.due = now
        self.tick(now)

    def tick(self, now):
        if self.write is not None:
            if not self.write.done():
                return
            self.write.result()
            self.write = None
        if self.pending and now >= self.due:
            message, delay = self.pending.popleft()
            self.write = self.worker.submit(self.sender.send_data, message)
            self.servos = self.targets(message)
            self.due = now + delay
