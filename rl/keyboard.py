"""Immediate terminal controls for a running RL episode."""

import os
import select
import sys
import termios
import tty
from contextlib import contextmanager


@contextmanager
def episode_keyboard():
    """Restore normal line input before labels, including after an interrupted episode."""
    if not sys.stdin.isatty():
        yield lambda: ""
        return

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)

    def poll():
        if not select.select([fd], [], [], 0)[0]:
            return ""
        data = os.read(fd, 256)
        if not data or b"\r" in data or b"\n" in data:
            return None
        # Ignore terminal escape sequences and unrelated input.
        if not all(c in b"ikjluo" for c in data):
            return ""
        return data.decode("ascii")

    try:
        tty.setcbreak(fd, termios.TCSANOW)
        yield poll
    finally:
        termios.tcsetattr(fd, termios.TCSAFLUSH, saved)
