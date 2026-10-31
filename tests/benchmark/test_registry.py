"""Model selections for public benchmark figures."""

import pytest
import yaml

from experiments.benchmark.registry import load_models


def test_model_selection_needs_no_native_runtime(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({"models": {"AlphaNovo": {"applicable_cells": ["species"]}, "RNoVA": {}}}))
    models = load_models(path)
    assert models["AlphaNovo"].applies_to("species")
    assert not models["AlphaNovo"].applies_to("ptm")
    assert models["RNoVA"].applies_to("ptm")


@pytest.mark.parametrize("selection", [[], ["species", "species"], "species", [None]])
def test_invalid_model_selection_fails(tmp_path, selection):
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({"models": {"AlphaNovo": {"applicable_cells": selection}}}))
    with pytest.raises(ValueError, match="distinct benchmark names"):
        load_models(path)
