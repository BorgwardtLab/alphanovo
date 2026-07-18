"""Forward package execution to the existing DIA search entrypoint."""

from pathlib import Path
from runpy import run_path


def main() -> None:
    """Execute the existing Hydra DIA search script."""
    script = Path(__file__).resolve().parents[1] / "dia_search.py"
    run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
