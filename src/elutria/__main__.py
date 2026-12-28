"""Module execution entry point enabling ``python -m elutria ...``."""

from __future__ import annotations

import sys

from elutria.cli import main

if __name__ == "__main__":
    sys.exit(main())
