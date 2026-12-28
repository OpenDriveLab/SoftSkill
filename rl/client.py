"""Use the same Piper, camera and hand setup as the π0.5 client."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference.client import activate_runtime, parse_args, run

if __name__ == "__main__":
    options = parse_args(rl=True)
    activate_runtime()
    try:
        run(*options)
    except KeyboardInterrupt:
        print("Interrupted. Unsubmitted clips were discarded.")
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
