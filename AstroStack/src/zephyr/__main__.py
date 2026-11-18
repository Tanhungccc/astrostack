"""``py -3.13 -m zephyr …`` — the standalone entry point."""

from __future__ import annotations

from zephyr.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
