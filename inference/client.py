"""Run dual-camera SoftSkill inference with ROS 2. Motion requires --execute."""

import argparse
import select
import sys
import termios
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_collection.core.config import DEFAULT_BAUDRATE, add_task_argument, hand_profile, read_task
from data_collection.core.runtime import activate_runtime

JOINTS = [f"joint{i}" for i in range(1, 7)]
MAX_AGE = 0.5


def parse_args(*, rl=False):
    parser = argparse.ArgumentParser(description="Run stage-aware RL on Piper." if rl else __doc__)
    add_task_argument(parser)
    if rl:
        parser.add_argument("--online", action="store_true", help="Label critical stages after execution")
        parser.set_defaults(stage=1)
    else:
        parser.add_argument("--stage", type=int, default=1, help="One-based prompt index")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010 if rl else 8000)
    parser.add_argument("--front-topic", default="/front_camera/image_raw")
    parser.add_argument("--wrist-topic", default="/wrist_camera/image_raw")
    parser.add_argument("--hand-port", default="/dev/ttyUSB0")
    parser.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Reset the hand and home the arm, then wait for Enter before inference",
    )
    args = parser.parse_args()
    if rl and args.online and not args.execute:
        parser.error("Online labels require --execute")
    try:
        task = read_task(args.task)
        selected = hand_profile(args.task, task)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    prompts = [s["prompt"] for s in task["stages"]]
    if not 1 <= args.stage <= len(prompts):
        parser.error(f"--stage must be between 1 and {len(prompts)}")
    if args.execute and not selected:
        parser.error(f"{args.task} has no hand profile. Only prediction is available.")
    if args.execute and not sys.stdin.isatty():
        parser.error("--execute needs an interactive terminal to confirm inference after homing.")
    sequences = selected[2] if selected else {}
    return args, prompts, sequences


def run(args, prompts, sequences):
    import numpy as np
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import String

    from data_collection.hardware.serial_io import SerialSender
    from inference.control import ActionBuffer, GestureFilter, Hand, Homing, joint_target
    from inference.protocol import connect_policy, observation, predict

    with ExitStack() as stack:
        rl = hasattr(args, "online")
        expected = dict(task=args.task, prompts=prompts, online=args.online) if rl else None
        socket = stack.enter_context(connect_policy(args.host, args.port, rl=expected))
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        node = rclpy.create_node("softskill_pi05")
        stack.callback(node.destroy_node)
        pool = ThreadPoolExecutor(max_workers=1)
        stack.callback(pool.shutdown, wait=False, cancel_futures=True)
        bridge = CvBridge()
        samples = {}
        stage = args.stage
        buffer = ActionBuffer()
        gesture = GestureFilter(sequences or range(4))
        future = None
        requested = 0.0
        epoch = 0
        request_epoch = 0
        hand = None
        if args.execute:
            publisher = node.create_publisher(JointState, "/joint_ctrl_single", 1)
            sender = SerialSender(args.hand_port, args.baudrate)
            stack.callback(sender.close)
            worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            hand = Hand(sender, sequences, worker, args.baudrate)
            hand.start(0, time.monotonic())
            node.create_timer(0.005, lambda: hand.tick(time.monotonic()))

        def receive(name):
            def callback(msg):
                if name == "joints" and args.execute:
                    # The Piper driver may republish a cached position at 200 Hz.
                    stamp = msg.header.stamp
                    if not (stamp.sec or stamp.nanosec):
                        return
                    if name in samples and stamp == samples[name][1].header.stamp:
                        return
                samples[name] = (time.monotonic(), msg)

            return callback

        def joint_positions():
            state = samples["joints"][1]
            positions = dict(zip(state.name, state.position))
            joints = np.array([positions.get(name, np.nan) for name in JOINTS])
            if not np.isfinite(joints).all():
                raise RuntimeError("Missing or invalid joint1..joint6 feedback. Stopping.")
            return joints

        def publish_arm(target):
            if rl and publisher.get_subscription_count() == 0:
                raise RuntimeError("Lost Piper controller. Stopping.")
            command = JointState()
            command.header.stamp = node.get_clock().now().to_msg()
            command.name = JOINTS
            command.position = target
            publisher.publish(command)

        def home_and_wait():
            print("Resetting hand | Waiting for /joint_states and Piper driver to home the arm", flush=True)
            deadline = time.monotonic() + 30
            motion = None
            waiting = False
            last_sample = None
            next_tick = 0.0
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=1 / 30)
                now = time.monotonic()
                if not rclpy.ok() or now < next_tick:
                    continue
                next_tick = now + 1 / 30
                if not waiting and now >= deadline:
                    raise RuntimeError("Homing timed out after 30 s. Check Piper feedback and driver.")
                if "joints" not in samples or publisher.get_subscription_count() == 0:
                    if motion is not None:
                        raise RuntimeError("Lost Piper driver before inference. Stopping.")
                    continue
                stamp = samples["joints"][0]
                if now - stamp > MAX_AGE:
                    raise RuntimeError("Stale /joint_states before inference. Stopping.")
                if stamp == last_sample:
                    continue
                last_sample = stamp
                joints = joint_positions()
                if motion is None:
                    print("Homing joint1..joint6 to zero | Ctrl+C to stop", flush=True)
                    motion = Homing(joints, now)
                if not waiting:
                    target = motion.step(joints, now)
                    if target is not None:
                        publish_arm(target)
                        continue
                    if hand.write is not None or hand.pending:
                        continue
                    # Discard keys pressed during motion. Only a new Enter starts inference.
                    termios.tcflush(sys.stdin, termios.TCIFLUSH)
                    waiting = True
                    print("Arm at zero | Press Enter to start inference (Ctrl+C to exit)", flush=True)
                if np.max(np.abs(joints)) > Homing.tolerance:
                    raise RuntimeError("Arm moved away from zero before inference. Stopping.")
                if select.select([sys.stdin], [], [], 0)[0]:
                    line = sys.stdin.readline()
                    if not line:
                        raise RuntimeError("Terminal closed before confirmation. Stopping.")
                    if line == "\n":
                        return True
                    print("Press Enter on an empty line to start inference.", flush=True)
            return False

        def reset_buffer():
            nonlocal buffer, epoch
            buffer = ActionBuffer()
            gesture.count = 0
            epoch += 1

        def change_stage(msg):
            nonlocal stage
            value = msg.data.strip()
            if value in prompts:
                index = prompts.index(value) + 1
            elif value in {str(i + 1) for i in range(len(prompts))}:
                index = int(value)
            else:
                node.get_logger().warning("Send a stage number or an exact task prompt on /instruction")
                return
            if index != stage:
                stage = index
                reset_buffer()
                print(f"Stage {stage} | {prompts[stage - 1]}", flush=True)

        def camera_obs(joints, prompt=""):
            front, wrist = [
                bridge.imgmsg_to_cv2(samples[key][1], desired_encoding="bgr8") for key in ("front", "wrist")
            ]
            return observation(joints, gesture.current, front, wrist, prompt)

        def tick():
            nonlocal future, requested, request_epoch
            now = time.monotonic()
            if len(samples) < 3 or any(now - stamp > MAX_AGE for stamp, _ in samples.values()):
                reset_buffer()
                return
            joints = joint_positions()
            if future is not None and future.done():
                actions = future.result()
                future = None
                if request_epoch == epoch and now - requested <= MAX_AGE:
                    buffer.merge(actions)
                    if not args.execute:
                        print(f"Stage {stage} | {actions[0].round(4)}", flush=True)
                else:
                    reset_buffer()
                    node.get_logger().warning("Discarded a stale prediction")
            if future is None and now - requested >= 1 / 3:
                obs = camera_obs(joints, prompts[stage - 1])
                requested, request_epoch = now, epoch
                future = pool.submit(predict, socket, obs)
            action = buffer.pop()
            if action is None:
                return
            code = gesture.update(action[6])
            if hand is not None:
                publish_arm(joint_target(action, joints))
                if code is not None:
                    hand.start(code, now)

        for number, prompt in enumerate(prompts, 1):
            print(f"{number}. {prompt}")
        node.create_subscription(JointState, "/joint_states", receive("joints"), qos_profile_sensor_data)
        if args.execute and not home_and_wait():
            return
        # Subscribe only after confirmation so pre-reset frames cannot enter the policy.
        node.create_subscription(Image, args.front_topic, receive("front"), qos_profile_sensor_data)
        node.create_subscription(Image, args.wrist_topic, receive("wrist"), qos_profile_sensor_data)
        if rl:
            from rl.robot import run_episode

            return run_episode(
                args, node, socket, pool, samples, joint_positions, camera_obs, publish_arm, gesture, hand
            )
        node.create_subscription(String, "/instruction", change_stage, 1)
        node.create_timer(1 / 30, tick)
        print("EXECUTING" if args.execute else "Prediction only", f"| Stage {stage} | {prompts[stage - 1]}")
        print(f"Waiting for {args.front_topic}, {args.wrist_topic} and /joint_states", flush=True)
        rclpy.spin(node)


if __name__ == "__main__":
    options = parse_args()
    activate_runtime()
    try:
        run(*options)
    except KeyboardInterrupt:
        pass
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
