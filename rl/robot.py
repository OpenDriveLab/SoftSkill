"""One real robot episode. Collect issued commands at control rate and label after stopping."""

import time
from collections import defaultdict, deque

import numpy as np

from inference.client import MAX_AGE
from inference.control import LOWER, UPPER, joint_target
from inference.protocol import msgpack_numpy
from rl.joint_motion import JointMotionLimiter
from rl.keyboard import episode_keyboard
from rl.nudge import ContactNudge
from rl.replay import CHUNK, STRIDE, chunks


def exchange(socket, **message):
    socket.send(msgpack_numpy.packb(message))
    packet = socket.recv(timeout=60)
    if isinstance(packet, str):
        raise RuntimeError(packet)
    return msgpack_numpy.unpackb(packet)


def submit(socket, stage, records, success):
    commands = np.array([r[1] for r in records], np.float32)
    corrected = np.array([r[2] for r in records], bool)
    actions, flags, _ = chunks(commands, corrected)
    for i, (action, flag) in enumerate(zip(actions, flags, strict=True)):
        exchange(
            socket, op="row", stage=stage, obs=records[i * STRIDE][0], commands=action, corrected=bool(flag)
        )
    exchange(socket, op="label", stage=stage, frames=len(records), success=success)


def _control(args, node, socket, pool, samples, joint_positions, camera_obs, publish_arm, gesture, hand, poll):
    import rclpy

    limiter = JointMotionLimiter(6, max_speed=0.6, max_acceleration=0.8)
    limiter.set_position_limits(LOWER, UPPER)
    records = defaultdict(list)
    instructions = {}
    phase = None
    queue = deque()
    future = target = active = None
    due = requested = next_publish = 0.0
    nudge = ContactNudge() if args.online else None
    consumed = 0
    print("Waiting for both cameras and joint feedback. Press Enter to end the episode.", flush=True)
    if args.online:
        print("During contact: i/k forward/back, j/l left/right, u/o up/down. Tap or hold without Enter.", flush=True)
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.002)
        now = time.monotonic()
        keys = poll()
        if keys is None:
            break
        if keys and nudge is not None and phase is not None and phase % 2:
            nudge.press(keys)
        if len(samples) < 3 or any(now - stamp > MAX_AGE for stamp, _ in samples.values()):
            if future is not None or phase is not None:
                raise RuntimeError("Lost fresh camera or joint feedback. Ending episode.")
            continue
        joints = joint_positions()
        if future is not None and now - requested > MAX_AGE:
            raise RuntimeError("Stale policy response. Ending episode.")
        if hand is not None and target is not None and now >= next_publish:
            next_publish = now + 1 / 200
            issued = joint_target(limiter.step(target, now=now), joints)
            publish_arm(issued)
            if active is not None:
                active[1][:6] = issued
        if now < due:
            continue
        if future is not None and future.done():
            reply = future.result()
            future = None
            actions = np.asarray(reply["actions"], np.float32)
            if actions.shape != (CHUNK, 7) or not np.isfinite(actions).all():
                raise RuntimeError("Invalid policy output")
            changed = phase != reply["phase"]
            if nudge is not None:
                nudge.replace_plan(changed)
            if changed:
                phase = reply["phase"]
                prompt = reply["prompt"]
                print(f"Phase {phase} | {prompt} | {'RL' if reply['actor'] else 'VLA'}", flush=True)
                gesture.count = 0
                consumed = 0
            queue = deque(actions[consumed:])
        obs = camera_obs(joints)
        if future is None and len(queue) <= CHUNK - 10:
            requested, consumed = now, 0
            if nudge is not None:
                nudge.begin_query()
            future = pool.submit(exchange, socket, op="query", obs=obs)
        if not queue:
            if target is not None:
                target = active = None
                limiter.hold(joints, now=now)
            due = now + 0.005
            continue
        action = queue.popleft()
        consumed += 1
        stage = (phase + 1) // 2 if phase % 2 else None
        due = now + (1 / 10 if stage else 1 / 30)
        code = gesture.update(action[6])
        if hand is None:
            print(action.round(4))
            continue
        if limiter.position is None:
            limiter.reset(joints, now=now)
        planned, corrected = action[:6], False
        if nudge is not None and stage:
            planned, corrected = nudge.step(planned, joints, now - samples["joints"][0], limiter.position)
        target = np.asarray(joint_target(planned, joints))
        if code is not None:
            hand.start(code, now)
        active = None
        if args.online and stage:
            instructions[stage] = prompt
            if len(records[stage]) >= 6000:
                raise RuntimeError("Critical stage exceeded 6000 control steps")
            command = np.array([*limiter.position, gesture.current], np.float32)
            active = [obs if len(records[stage]) % STRIDE == 0 else None, command, corrected]
            records[stage].append(active)
    return records, instructions, future


def run_episode(args, node, socket, pool, samples, joint_positions, camera_obs, publish_arm, gesture, hand):
    import rclpy

    with episode_keyboard() as poll:
        records, instructions, future = _control(
            args, node, socket, pool, samples, joint_positions, camera_obs, publish_arm, gesture, hand, poll
        )

    if not rclpy.ok():
        return
    print("Stopped arm commands. Finishing the current hand sequence.", flush=True)
    while hand is not None and (hand.pending or hand.write is not None):
        rclpy.spin_once(node, timeout_sec=0.01)
    if future is not None:
        future.result()
    exchange(socket, op="end")
    for stage, clip in records.items():
        if len(clip) <= STRIDE:
            print(f"Skipping stage {stage} with fewer than two sampled rows")
            continue
        while True:
            answer = input(
                f"Stage {stage} {instructions[stage]} ({len(clip)} steps) | s success / d failure / x skip > "
            ).strip()
            if answer in {"s", "d", "x"}:
                break
        if answer != "x":
            print(f"Recomputing stage {stage} references with the frozen policy...", flush=True)
            submit(socket, stage, clip, answer == "s")
            print(f"Saved stage {stage}", flush=True)
    print("Episode ended. Start a new client for the next trial.")
