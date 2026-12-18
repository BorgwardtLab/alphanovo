"""Loading of plasma workflow profiles."""

import shutil
from pathlib import Path

from pyprojroot import here

from experiments.plasma.provenance.provenance_common import load_config


def test_a_copied_profile_takes_precedence_over_the_checkout(tmp_path: Path) -> None:
    """An edited copy of the profiles composes from its own directory, not from the checkout's experiments/."""
    copy = tmp_path / "plasma"
    shutil.copytree(here() / "experiments" / "plasma", copy, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    profile = copy / "analysis.yaml"
    profile.write_text(profile.read_text().replace("results: ${roots.analysis}/results", "results: edited/results"))

    assert load_config(profile)["results"] == "edited/results"
