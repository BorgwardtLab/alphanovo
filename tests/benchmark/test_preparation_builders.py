"""Shared preparation retains training split choices and PTM sampling populations."""

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import yaml
from typer.testing import CliRunner

from alphanovo.peptides import parse_modified_sequence
from experiments.benchmark import build_training_exclusions
from experiments.benchmark.build_ptm_holdout import (
    _stratum_rng,
    _write_arrow,
    allocate_cap,
    parse_psm_tokens,
    plan_strata,
    prepare_holdout,
    stratum_tokens,
)
from experiments.benchmark.build_training_exclusions import app, peptides_from_mgf
from experiments.benchmark.evaluation import load_references
from experiments.benchmark.spectrum_identity import iter_mgf_metadata


@pytest.fixture
def training_config(tmp_path):
    config = {
        "output_dir": "exclusions",
        "parquet_batch_rows": 1,
        "build_sources": ["training"],
        "sources": {},
    }
    return tmp_path / "training.yaml", config


@pytest.mark.parametrize("format_name", ["hf_parquet", "hf_csv", "mgf", "mgf_zip"])
def test_collectors_preserve_configured_training_splits(training_config, tmp_path, monkeypatch, format_name):
    path_config, config = training_config
    spec = {"format": format_name, "models": ["AlphaNovo"], "note": "fixture"}
    if format_name == "hf_parquet":
        source = tmp_path / "train.parquet"
        pd.DataFrame({"sequence": ["PEPTIDE", "AC[+57.02]DEK"], "extra": [1, 2]}).to_parquet(source)
        spec.update(repo="fixture", globs=["train*.parquet"], column="sequence")
    elif format_name == "hf_csv":
        source = tmp_path / "training.csv"
        source.write_text("split,sequence\ntrain,PEPTIDE\nval,AC[+57.02]DEK\ntest,OTHER\n")
        spec.update(
            repo="fixture", file=source.name, column="sequence", split_column="split", keep_splits=["train", "val"]
        )
    elif format_name == "mgf":
        source = tmp_path / "train.mgf"
        source.write_text("SEQ=PEPTIDE\nSEQ=AC[+57.02]DEK\n")
        spec.update(directory=".", files=[source.name])
    else:
        source = tmp_path / "spectra.zip"
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("train.mgf", "SEQ=PEPTIDE\n")
            archive.writestr("val.mgf", "SEQ=AC[+57.02]DEK\n")
            archive.writestr("test.mgf", "SEQ=OTHER\n")
        spec.update(url=source.as_uri(), members=["train.mgf", "val.mgf"])
    filesystem = SimpleNamespace(glob=lambda pattern: [str(source)], open=lambda name: source.open("rb"))
    monkeypatch.setattr(build_training_exclusions, "HfFileSystem", lambda: filesystem)
    config["sources"]["training"] = spec
    path_config.write_text(yaml.safe_dump(config))
    result = CliRunner().invoke(app, ["build", "--config", str(path_config)])
    assert result.exit_code == 0, result.exception
    output = tmp_path / "exclusions"
    assert (output / "training.txt").read_text().splitlines() == ["ACDEK", "PEPTLDE"]
    (entry,) = json.loads((output / "manifest.json").read_text())
    assert entry["unique_peptides"] == 2
    assert (output / "collection.log").is_file()


def test_training_labels_normalize_without_losing_terminal_or_negative_modifications():
    lines = ["SEQ=[+42.011]-PEPTIDE\n", "SEQ=M[-1.0]PEPTLDE\n", "SEQ=PEPTIDE\n"]
    target = {"EXISTING"}
    assert peptides_from_mgf(lines, target) == 3
    assert target == {"EXISTING", "PEPTLDE", "MPEPTLDE"}


@pytest.mark.parametrize(("cap", "group_counts"), [(2, (1, 1)), (4, (1, 3)), (20, (2, 6))])
def test_ptm_cap_retains_proportional_project_charge_sampling(cap, group_counts):
    groups = {("project_a", 2): [0, 1], ("project_b", 3): list(range(2, 8))}
    selected = allocate_cap(groups, cap, _stratum_rng(42, "stratum"))
    assert len(selected) == min(cap, 8)
    assert selected == sorted(set(selected))
    assert (sum(index < 2 for index in selected), sum(index >= 2 for index in selected)) == group_counts
    assert selected == allocate_cap(dict(reversed(list(groups.items()))), cap, _stratum_rng(42, "stratum"))


@pytest.fixture(params=[0, None], ids=["zero-charge", "missing-charge"])
def ptm_source(tmp_path, request):
    table = pa.table(
        {
            "sequence": ["MSKK", "MS", "MSKK", "N"],
            "mods": [
                "Oxidation@M;Phospho@S;GG@K;Glutarylation@K",
                "Oxidation@M",
                "Oxidation@M;Phospho@S;GG@K;Glutarylation@K",
                "Deamidated@N",
            ],
            "mod_sites": ["1;2;3;4", "1", "1;2;3;4", "1"],
            "source_file": ["acquisition.raw"] * 4,
            "source_spectrum_id": ["1", "2", "1", "3"],
            "metadata_project_name": ["project_a", "project_b", "project_a", "project_a"],
            "spec_idx": [0, 1, 2, 3],
            "charge": [2, request.param, 2, 2],
            "charge_observed": [2, request.param, 2, 2],
            "precursor_mz": [999.0] * 4,
            "precursor_mz_observed": [500.0] * 4,
            "rt": [2.0] * 4,
            "rt_norm": [0.5] * 4,
            "mzs": [[100.0, 200.0]] * 4,
            "intensities": [[1.0, 2.0]] * 4,
        }
    )
    source = tmp_path / "source"
    _write_arrow(table, source)
    return source


def test_ptm_strata_keep_full_labels_and_write_equivalent_prepared_formats(ptm_source, tmp_path):
    output = tmp_path / "prepared"
    manifest = prepare_holdout(ptm_source, output, dataset="ptm", cap=5000, psms_min=1, seed=42).set_index("stratum")
    assert manifest.psm_entries_available.to_dict() == {
        "oxidation_m": 3,
        "phospho_s": 2,
        "gg_k": 2,
        "glutarylation_k": 2,
    }
    assert manifest.psms_emitted.to_dict() == {"oxidation_m": 2, "phospho_s": 1, "gg_k": 1, "glutarylation_k": 1}
    entries = yaml.safe_load((output / "references.yaml").read_text())["references"]
    references = load_references(entries, parent=output)
    assert len(references) == 5
    modified = references.loc[references.sequence.eq("MSKK")]
    assert modified.mods.tolist() == ["Oxidation@M;Phospho@S;GG@K;Glutarylation@K"] * 4
    assert modified.mod_sites.tolist() == ["1;2;3;4"] * 4
    assert not references.backbone_id.eq("N").any()
    mapping = pd.read_parquet(output / "input_mapping.parquet")
    assert all(Path(path).is_file() for path in mapping.native_path)
    assert mapping.groupby("input_format").size().to_dict() == {"hdf": 5, "mgf": 5}
    for stratum in manifest.index:
        path = output / "ptm" / stratum / stratum
        selected = references.loc[references.species.eq(stratum)]
        with h5py.File(path.with_suffix(".hdf")) as handle:
            group = handle["library/precursor_df"]
            for column in ("source_file", "source_spectrum_id", "sequence", "mods", "mod_sites"):
                assert group[column].asstr()[:].tolist() == selected[column].tolist()
            assert set(group["precursor_mz"][:]) == {999.0}
        metadata = iter_mgf_metadata(path.with_suffix(".mgf"))
        for entry, psm in zip(metadata, selected.itertuples(), strict=True):
            sequence, mods, sites, _ = parse_modified_sequence(entry["seq"])
            assert (sequence, ";".join(mods), ";".join(map(str, sites))) == (psm.sequence, psm.mods, psm.mod_sites)
            assert (entry["source_file"], entry["scans"]) == (psm.source_file, psm.input_entry_id)
            assert "source_spectrum_id" not in entry
            assert float(entry["pepmass"]) == 500.0
            assert float(entry["rtinseconds"]) == 120.0
    with pa.memory_map(str(ptm_source / "data-00000-of-00001.arrow"), "rb") as stream:
        charge_unknown = pa.ipc.open_stream(stream).read_all().column("charge_observed")[1].as_py()
    with h5py.File(output / "ptm/oxidation_m/oxidation_m.hdf") as handle:
        np.testing.assert_equal(
            handle["library/precursor_df/charge"][:], [2, np.nan if charge_unknown is None else charge_unknown]
        )
    with pytest.raises(FileExistsError):
        prepare_holdout(ptm_source, output, dataset="ptm", cap=5000, psms_min=1, seed=42)


def test_exclusion_cache_fails_on_first_invalid_training_label(training_config, tmp_path):
    path_config, config = training_config
    source = tmp_path / "train.mgf"
    source.write_text("SEQ=PEPTIDE\nSEQ=PEP/TIDE\nSEQ=INVALID!\n")
    config["sources"]["training"] = {
        "format": "mgf",
        "directory": ".",
        "files": [source.name],
        "models": ["AlphaNovo"],
        "note": "fixture",
    }
    path_config.write_text(yaml.safe_dump(config))
    output = tmp_path / "exclusions" / "training.txt"
    output.parent.mkdir()
    output.write_text("EXISTING\n")
    with pytest.raises(ValueError, match="Invalid training peptide label 'PEP/TIDE'"):
        CliRunner().invoke(app, ["build", "--config", str(path_config)], catch_exceptions=False)
    assert output.read_text() == "EXISTING\n"


@pytest.fixture
def stratum_labels():
    return pa.table(
        {
            "sequence": ["AM", "AM", "EP", "QP", "N", "MS"],
            "mods": [
                "Amidated@Protein_C-term",
                "Amidated@Any_C-term",
                "Glu->pyro-Glu@E^Any_N-term",
                "Gln->pyro-Glu@Q^Any_N-term",
                "Deamidated@N",
                "Oxidation@M;Phospho@S",
            ],
            "mod_sites": ["-1", "-1", "1", "1", "1", "1;2"],
            "metadata_project_name": ["project"] * 6,
            "charge": [2] * 6,
        }
    )


def test_ptm_strata_merge_isobaric_labels_without_rewriting_chemistry(stratum_labels):
    strata, display, returned = plan_strata(stratum_labels)
    assert strata == {
        "amidated_any_c_term": {("project", 2): [0, 1]},
        "gln_pyro_glu_q_any_n_term": {("project", 2): [2, 3]},
        "oxidation_m": {("project", 2): [5]},
        "phospho_s": {("project", 2): [5]},
    }
    assert display["amidated_any_c_term"] == "Amidated@Any_C-term"
    assert returned.equals(stratum_labels)
    pairs = parse_psm_tokens("Amidated@Protein_C-term", "-1", "AM")
    assert pairs == [("Amidated@Protein_C-term", -1)]
    assert stratum_tokens(pairs) == {"Amidated@Any_C-term"}


@pytest.mark.parametrize(
    ("mods", "sites", "message"),
    [
        ("", "", "unmodified PSM"),
        ("Unknown@M", "1", "Unknown modification"),
        ("Oxidation@M", "3", "outside"),
        ("Oxidation@M", "-2", "outside"),
        ("Oxidation@M;Phospho@S", "1", "modifications but"),
        ("Oxidation@M;Phospho@S", "1;1", "two modifications share site"),
    ],
)
def test_ptm_stratum_assignment_rejects_invalid_labels(mods, sites, message):
    table = pa.table(
        {"sequence": ["MS"], "mods": [mods], "mod_sites": [sites], "metadata_project_name": ["project"], "charge": [2]}
    )
    with pytest.raises(ValueError, match=message):
        plan_strata(table)
