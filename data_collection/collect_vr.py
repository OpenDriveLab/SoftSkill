"""Collect demonstrations with VR hand gestures."""

from core.runtime import activate_runtime

if __name__ == "__main__":
    activate_runtime()
    from core.cli import main

    main(vr=True)
