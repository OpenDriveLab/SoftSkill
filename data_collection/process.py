"""Batch process raw recordings using the same pipeline as the side button."""

from core.runtime import activate_runtime

if __name__ == "__main__":
    activate_runtime()
    from core.processing import main

    raise SystemExit(main())
