"""Run a frozen stage-aware policy, optionally learning from operator-labelled robot clips."""

import argparse
import logging
import threading
from pathlib import Path

import jax
import numpy as np
from websockets.sync.server import serve

from data_collection.core.config import add_task_argument
from rl.inputs import TOKENIZER
from rl.learner import Online, start_run
from rl.policy import Frozen, load_metadata
from rl.session import Episode


def handler(frozen, run, online):
    from openpi_client import msgpack_numpy

    lock = threading.Lock()

    def handle(socket):
        if not lock.acquire(blocking=False):
            socket.close(1013, "Robot session already active")
            return
        try:
            episode = Episode(frozen, run, online)
            socket.send(
                msgpack_numpy.packb(
                    dict(protocol="softskill-rl-1", task=run.task, prompts=run.prompts, online=bool(online))
                )
            )
            for packet in socket:
                reply = episode.request(msgpack_numpy.unpackb(packet))
                socket.send(msgpack_numpy.packb(reply))
        except Exception:
            logging.exception("Ending RL session")
            socket.close(1011, "See policy server logs")
        finally:
            lock.release()

    return handle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_task_argument(parser)
    parser.add_argument("--token-dir", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--online", action="store_true", help="Enable learning and exploration")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Continue a SoftSkill online run in place")
    mode.add_argument("--pretrained-dir", type=Path, help="Warm-start a new online run from Stage B weights")
    parser.add_argument("--learning-starts", type=int)
    parser.add_argument("--actor-starts", type=int)
    parser.add_argument("--critic-warmup", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    if not args.online and (args.resume or args.pretrained_dir):
        parser.error("Use --online to continue training. Deployment reads --run-dir directly.")
    if any(v is not None and v < 1 for v in (args.batch_size, args.learning_starts)) or any(
        v is not None and v < 0 for v in (args.actor_starts, args.critic_warmup)
    ):
        parser.error("Invalid update schedule")
    if jax.default_backend() != "gpu":
        parser.error("An NVIDIA GPU is required. Run bash training/install.sh.")
    try:
        step, meta, stats, source = load_metadata(args.task, args.token_dir, args.stage_dir)
        run = start_run(args, source)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    try:
        frozen = Frozen(args.token_dir, step, meta, stats, args.tokenizer)
        serve_run(args, run, frozen)
    finally:
        run.close()


def serve_run(args, run, frozen):
    # Compile before the robot connects, without retaining any query history.
    blank = np.zeros((224, 224, 3), np.uint8)
    obs = {
        "observation/state": np.zeros(7, np.float32),
        "observation/front_image": blank,
        "observation/wrist_image": blank,
    }
    example = frozen.encode(obs, run.prompts[0])
    frozen.phase([example])
    # Online actors can become ready later, so compile them even during warmup.
    ready = [i for i in range(1, len(run.prompts) + 1) if run.actor(i) is not None]
    if args.online or ready:
        params = next(iter(run.actor_params_by_segment.values())) if args.online else run.actor(ready[0])
        inputs = [jax.numpy.asarray(example[k])[None] for k in ("z", "state", "a_ref")]
        run.mean(params, *inputs).block_until_ready()
        if args.online:
            run.sample(params, frozen.rng, *inputs).block_until_ready()
    else:
        print("RL disabled | No actor is ready. Using π0.5 for all stages.")
    for i, prompt in enumerate(run.prompts, 1):
        print(f"Stage {i} | {prompt} | {'actor' if i in ready else 'VLA'}")
    online = Online(run) if args.online else None
    try:
        accept = handler(frozen, run, online)
        with serve(
            accept, args.host, args.port, compression=None, max_size=2**20, ping_interval=None
        ) as server:
            print(f"{'Online learning' if online else 'Deployment'} | listening on {args.host}:{args.port}")
            server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping server")


if __name__ == "__main__":
    main()
