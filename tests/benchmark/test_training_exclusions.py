import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from typer.testing import CliRunner

from experiments.benchmark import build_training_exclusions, deleak_v2
from experiments.benchmark.build_training_exclusions import (
    _bare,
    _collect_mgf_corpus,
    _merge_manifest,
    _record,
    app,
    peptides_from_mgf,
)

runner = CliRunner()


@pytest.fixture
def exclusion_config(tmp_path):
    canonical = {}
    for name, sequence in (("capped20", "CAPPED"), ("massivekb", "MASSIVE")):
        path = tmp_path / f"{name}.txt"
        path.write_text(sequence + "\n")
        canonical[name] = str(path)
    cache_dir = tmp_path / "training_sources"
    cache_dir.mkdir()
    entries = []
    for name in ("A", "B"):
        path = cache_dir / f"model_{name}.txt"
        path.write_text(f"MODEL{name}\n")
        entries.append({"name": name, "models": [f"Model{name}"], "output": str(path)})
    (cache_dir / "manifest.json").write_text(json.dumps(entries))
    config = {
        "output_dir": str(cache_dir),
        "canonical_caches": canonical,
        "parquet_batch_rows": 1,
        "audit_cells": ["test_benchmark"],
        "build_sources": ["local"],
        "sources": {"local": {"format": "mgf"}},
    }
    path = tmp_path / "training_exclusions.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, config


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        ("[+42.011]-M[+15.995]AR[+0.984]IIIER", "MARLLLER"),
        ("VVVIPYVS[+79.966]SR", "VVVLPYVSSR"),
        ("PEPTIDE", "PEPTLDE"),
        ("PEPTLDE", "PEPTLDE"),
    ],
)
def test_bare_strips_modifications_and_normalizes_isoleucine(sequence, expected):
    assert _bare(sequence) == expected


@pytest.mark.parametrize("use_file", [True, False], ids=["file", "stream"])
def test_peptides_from_mgf_extracts_and_accumulates_labels(tmp_path, use_file):
    lines = ["BEGIN IONS\n", "SEQ=+42.011PEPTIDE\n", "SEQ=AC[+57.02]DEK\n", "SEQ=PEP/TIDE\n", "END IONS\n"]
    target = {"ALREADYK"}
    if use_file:
        source = tmp_path / "spectra.mgf"
        source.write_text("".join(lines))
    else:
        source = iter(lines)
    peptides, read, rejected = peptides_from_mgf(source, target)
    assert peptides is target
    assert peptides == {"ALREADYK", "PEPTLDE", "ACDEK"}
    assert (read, rejected) == (3, 1)


def test_collect_mgf_corpus_requires_and_combines_every_named_file(tmp_path):
    (tmp_path / "a.mgf").write_text("BEGIN IONS\nSEQ=PEPTIDE\nEND IONS\n")
    (tmp_path / "b.mgf").write_text("BEGIN IONS\nSEQ=AC[+57.02]DEK\nEND IONS\n")
    spec = {"directory": tmp_path, "files": ["a.mgf", "b.mgf"]}
    peptides, provenance = _collect_mgf_corpus(spec)
    assert peptides == {"PEPTLDE", "ACDEK"}
    assert provenance["files"] == ["a.mgf", "b.mgf"]
    assert (provenance["seq_lines_read"], provenance["seq_lines_rejected"]) == (2, 0)
    spec["files"] = ["a.mgf", "missing.mgf"]
    with pytest.raises(FileNotFoundError, match="required annotated training MGF is missing"):
        _collect_mgf_corpus(spec)


def test_record_rejects_empty_cache_and_manifest_replaces_matching_sources(tmp_path):
    path = tmp_path / "training.txt"
    spec = {"models": ["ModelA"], "note": "fixture"}
    with pytest.raises(ValueError, match="'training' yielded no peptides"):
        _record("training", spec, set(), {}, path)
    assert not path.exists()
    entry = _record("training", spec, {"PEPTLDE"}, {"seq_lines_read": 1}, path)
    assert path.read_text() == "PEPTLDE\n"
    assert entry["unique_peptides"] == 1
    manifest = tmp_path / "manifest.json"
    _merge_manifest(manifest, [entry, {"name": "other", "unique_peptides": 2}])
    _merge_manifest(manifest, [{**entry, "unique_peptides": 9}, {"name": "third", "unique_peptides": 3}])
    assert {entry["name"]: entry["unique_peptides"] for entry in json.loads(manifest.read_text())} == {
        "training": 9,
        "other": 2,
        "third": 3,
    }


@pytest.mark.parametrize(
    ("model_names", "missing", "expected"),
    [
        (None, False, {"CAPPED", "MASSLVE", "MODELA", "MODELB"}),
        (["ModelA"], False, {"CAPPED", "MASSLVE", "MODELA"}),
        (None, True, None),
    ],
    ids=["all-sources", "selected-model", "missing-manifest"],
)
def test_strict_sequence_sources_follow_dataset_config(exclusion_config, model_names, missing, expected):
    config_path, config = exclusion_config
    manifest = Path(config["output_dir"]) / "manifest.json"
    if missing:
        manifest.unlink()
        with pytest.raises(FileNotFoundError, match="strict sequence isolation manifest"):
            deleak_v2.strict_sequence_exclusion_sources(model_names, config_path=config_path)
        return
    sources = deleak_v2.strict_sequence_exclusion_sources(model_names, config_path=config_path)
    assert {Path(path) for path in config["canonical_caches"].values()}.issubset(sources)
    assert len(sources) == (4 if model_names is None else 3)
    assert (
        deleak_v2.load_strict_sequence_exclusion_union(sources, model_names=model_names, config_path=config_path)
        == expected
    )


@pytest.mark.parametrize("format_name", ["hf_parquet", "hf_csv", "mgf", "mgf_zip"])
def test_build_uses_configured_corpus_format_and_training_splits(tmp_path, exclusion_config, monkeypatch, format_name):
    config_path, config = exclusion_config
    spec = {"format": format_name, "models": ["ModelA"], "note": "fixture"}
    expected = {"PEPTLDE", "ACDEK"}
    if format_name == "hf_parquet":
        path = tmp_path / "train.parquet"
        pq.write_table(pa.table({"sequence": ["PEPTIDE", "AC[+57.02]DEK"], "ignored": [1, 2]}), path)
        spec.update(repo="fixture", globs=["train*.parquet"], column="sequence")
    elif format_name == "hf_csv":
        path = tmp_path / "psms.csv"
        path.write_text("split,sequence\ntrain,PEPTIDE\nval,AC[+57.02]DEK\ntest,EXCLUDED\n")
        spec.update(
            repo="fixture", file=path.name, column="sequence", split_column="split", keep_splits=["train", "val"]
        )
    elif format_name == "mgf":
        path = tmp_path / "train.mgf"
        path.write_text("SEQ=PEPTIDE\nSEQ=AC[+57.02]DEK\n")
        spec.update(directory=str(tmp_path), files=[path.name])
    else:
        path = tmp_path / "spectra.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("train.mgf", "SEQ=PEPTIDE\n")
            archive.writestr("val.mgf", "SEQ=AC[+57.02]DEK\n")
            archive.writestr("test.mgf", "SEQ=EXCLUDED\n")
        spec.update(url=path.as_uri(), members=["train.mgf", "val.mgf"])
    fs = SimpleNamespace(glob=lambda pattern: [str(path)], open=lambda name: path.open("rb"))
    monkeypatch.setattr(build_training_exclusions, "HfFileSystem", lambda: fs)
    config["sources"] = {"local": spec}
    config_path.write_text(yaml.safe_dump(config))
    result = runner.invoke(app, ["build", "--config", str(config_path)])
    assert result.exit_code == 0, result.exception
    output = Path(config["output_dir"]) / "local.txt"
    assert set(output.read_text().splitlines()) == expected
    entries = {entry["name"]: entry for entry in json.loads((output.parent / "manifest.json").read_text())}
    assert entries["local"]["models"] == ["ModelA"]
    assert entries["local"]["unique_peptides"] == 2


@pytest.mark.parametrize("selected", [["unknown"], ["local", "local"]], ids=["unknown-source", "duplicate-source"])
def test_build_rejects_invalid_source_selection(exclusion_config, selected):
    config_path, config = exclusion_config
    arguments = ["build", "--config", str(config_path)]
    for source in selected:
        arguments.extend(["--only", source])
    result = runner.invoke(app, arguments)
    assert result.exit_code != 0
    assert not (Path(config["output_dir"]) / "local.txt").exists()


def test_audit_uses_configured_sources_and_counts_spectra_and_unique_peptides(tmp_path, exclusion_config):
    config_path, config = exclusion_config
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    with h5py.File(hdf_dir / "species.hdf", "w") as handle:
        handle.create_dataset("library/precursor_df/sequence", data=[b"CAPPED", b"MODELA", b"UNSEEN", b"UNSEEN"])
    datasets = tmp_path / "datasets.yaml"
    datasets.write_text(
        yaml.safe_dump(
            {
                "root": str(tmp_path),
                "cells": {"test_benchmark": {"species_set": "test", "hdf_dir": "hdf", "mgf_dir": "mgf"}},
            }
        )
    )
    result = runner.invoke(app, ["audit", "--config", str(config_path), "--datasets", str(datasets)])
    assert result.exit_code == 0, result.exception
    frame = pd.read_csv(Path(config["output_dir"]) / "strict_sequence_overlap_audit.csv")
    assert len(frame) == 1
    counts = frame.iloc[0]
    assert (counts["leaked_spectra"], counts["leaked_peptides"]) == (4, 3)
    assert (counts["current_retained_spectra"], counts["current_retained_peptides"]) == (3, 2)
    assert (counts["strict_sequence_retained_spectra"], counts["strict_sequence_retained_peptides"]) == (2, 1)
