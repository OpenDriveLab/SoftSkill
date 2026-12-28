"""Non-blocking audio cues for operators wearing the headset."""

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

_RATE = 44100
_PLAYER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recording-audio")
_COMMANDS = (
    ("aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(_RATE), "-c", "1"),
    ("paplay", "--raw", "--format=s16le", f"--rate={_RATE}", "--channels=1"),
)


@lru_cache(maxsize=8)
def _pcm(repeat, interval_s):
    # Match the original 1 kHz, 150 ms tone. Keep a short silence between
    # pulses when the alarm's onset interval is shorter than a single beep.
    samples = np.arange(round(_RATE * 0.15))
    tone = (16383.5 * np.sin(2 * np.pi * 1000 * samples / _RATE)).astype("<i2")
    step = round(_RATE * interval_s)
    burst = np.zeros((repeat - 1) * step + len(tone), dtype="<i2")
    for i in range(repeat - 1):
        length = min(len(tone), step - round(0.03 * _RATE))
        burst[i * step : i * step + length] = tone[:length]
    burst[-len(tone) :] = tone
    return burst.tobytes()


def _play(repeat, interval_s, requested):
    # Drop stale cues after an audio device stalls.
    if time.monotonic() - requested > 0.8:
        return
    for command in _COMMANDS:
        try:
            subprocess.run(
                command,
                input=_pcm(repeat, interval_s),
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=2,
            )
            return
        except (OSError, subprocess.SubprocessError):
            continue
    for i in range(repeat):
        if i:
            time.sleep(interval_s)
        print("\a", end="", flush=True)


def beep(repeat=1, interval_s=0.15):
    """Queue a cue without delaying the camera or the hand controller."""
    _PLAYER.submit(_play, repeat, interval_s, time.monotonic())
