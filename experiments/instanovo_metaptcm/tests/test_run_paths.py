"""Prevent output creation through direct, aliased or original-source input paths."""

import json

import pytest
from experiments.instanovo_metaptcm.run_paths import validate_output_directory


@pytest.fixture
def inputs(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    train = data / "train.parquet"
    valid = data / "valid.parquet"
    residues = data / "residues.yaml"
    for path in (train, valid, residues):
        path.write_text("fixed scientific input")
    original = tmp_path / "original_source"
    original.mkdir()
    manifest = data / "conversion_manifest.json"
    manifest.write_text(
        json.dumps({"source_root": str(original), "validation_root": str(original)})
    )
    return train, valid, residues, original


@pytest.mark.parametrize("location", ["inputs", "ancestor", "original", "symlink"])
def test_output_guard_prevents_any_source_tree_writes(tmp_path, inputs, location):
    train, valid, residues, original = inputs
    before = {
        path: (path.stat().st_mtime_ns, path.read_bytes())
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    output = train.parent / "outputs"
    if location == "ancestor":
        output = tmp_path
    elif location == "original":
        output = original / "outputs"
    elif location == "symlink":
        alias = tmp_path / "alias"
        alias.symlink_to(original, target_is_directory=True)
        output = alias / "outputs"
    with pytest.raises(ValueError, match="read-only input"):
        validate_output_directory(output, str(train), {"species": [str(valid)]}, residues)
    after = {
        path: (path.stat().st_mtime_ns, path.read_bytes())
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert before == after
    assert not (original / "outputs").exists()
    assert not (train.parent / "outputs").exists()


def test_sibling_output_allowed_without_creating_it(tmp_path, inputs):
    train, valid, residues, _ = inputs
    output = tmp_path / "training"
    assert validate_output_directory(output, str(train), [str(valid)], residues) == output
    assert not output.exists()
