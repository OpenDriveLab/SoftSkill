"""ManusBridge ZeroMQ client. One thread owns the REQ socket."""

import threading
import time

import numpy as np
import zmq


class ManusDataCollector:
    def __init__(self, endpoint="tcp://localhost:5555"):
        self.endpoint = endpoint
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.latest = (None, None, None)
        self.worker = threading.Thread(target=self._listen, daemon=True)

    def initialize(self):
        self.worker.start()
        if self.ready.wait(5):
            return True
        self.close()
        return False

    def _listen(self):
        ctx = zmq.Context.instance()
        while not self.stop.is_set():
            # Recreate the REQ socket after a timeout to restart request/reply order.
            with ctx.socket(zmq.REQ) as socket:
                socket.linger = 0
                socket.rcvtimeo = 500
                socket.sndtimeo = 500
                socket.connect(self.endpoint)
                while not self.stop.is_set():
                    try:
                        socket.send_string("GET_ERGO_DATA")
                        packet = socket.recv_json()
                        received = time.time()
                        if packet.get("type") != "ergo_data":
                            continue
                        hands = [
                            np.array(self._flatten_hand(packet[key]), dtype=float)
                            for key in ("left", "right")
                        ]
                        if not np.isfinite(hands).all():
                            continue
                        with self.lock:
                            self.latest = (*hands, received)
                        self.ready.set()
                    except zmq.ZMQError:
                        break
                    except (AttributeError, KeyError, TypeError, ValueError):
                        continue
                    self.stop.wait(0.001)

    def close(self):
        self.stop.set()
        self.worker.join(timeout=1.2)

    def read_data(self):
        with self.lock:
            sample = self.latest
            self.latest = (None, None, None)
            return sample

    def _flatten_hand(self, hand: dict):
        values = []

        finger_order = [
            "thumb",
            "index",
            "middle",
            "ring",
            "pinky",
        ]

        for finger in finger_order:
            data = hand[finger]

            values.append(data["spread"])

            if finger == "thumb":
                values.extend(
                    [
                        data["cmc"],
                        data["mcp"],
                        data["ip"],
                    ]
                )
            else:
                values.extend(
                    [
                        data["mcp"],
                        data["pip"],
                        data["dip"],
                    ]
                )

        return values
