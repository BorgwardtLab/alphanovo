#!/usr/bin/env python3
"""Run the Hydra DDA entry point from a script path."""

import sys
from pathlib import Path
from runpy import run_module


def main() -> None:
    """Expose the repository packages and execute the canonical Hydra handler."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    run_module("scripts.dda_search", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
