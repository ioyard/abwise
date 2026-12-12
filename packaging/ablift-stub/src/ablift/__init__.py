"""ablift has been renamed to abwise. This package only says so."""

import sys

MESSAGE = "ablift has been renamed to abwise. Install with: uv tool install abwise"


def main() -> None:
    print(MESSAGE, file=sys.stderr)
    raise SystemExit(1)
