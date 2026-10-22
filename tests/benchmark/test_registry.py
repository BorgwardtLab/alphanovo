"""Portable curated paths and model selections for public benchmark figures."""

import pytest
import yaml

from experiments.benchmark.registry import load_datasets, load_models


def test_curated_paths_resolve_from_configuration(tmp_path, monkeypatch):
    configuration = tmp_path / "configuration"
    configuration.mkdir()
    path = configuration / "datasets.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "root": "../curated",
                "cells": {
                    "species_deleaked": {
                        "species_set": "species",
                        "hdf_dir": "references/hdf",
                        "mgf_dir": "references/mgf",
                    },
                },
            },
        ),
    )
    monkeypatch.chdir(tmp_path.parent)
    benchmark = load_datasets(path)["species_deleaked"]
    assert benchmark.hdf_dir == tmp_path / "curated/references/hdf"
    assert benchmark.mgf_dir == tmp_path / "curated/references/mgf"
    assert benchmark.is_deleaked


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


@pytest.mark.parametrize("model", ["alphanovo", "RNovA", "UnknownModel"])
def test_model_registry_rejects_noncanonical_names(tmp_path, model):
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({"models": {"AlphaNovo": {}, model: {}}}))
    with pytest.raises(ValueError, match="canonical model names"):
        load_models(path)
