import gzip
import io
from pathlib import Path

import pandas as pd
import prism_data
import pytest
from build_deliverables import (
    _infer_target_modality,
    app,
    canonical_gain,
    category_breakdown,
    dda_vs_dia,
    variant_peptides,
)
from typer.testing import CliRunner


@pytest.fixture
def ids_cds() -> pd.DataFrame:
    """Simple identifications with only CDS category."""
    return pd.DataFrame(
        {
            "category": ["CDS", "CDS", "CDS"],
            "Sequence": ["SEQ1", "SEQ2", "SEQ1"],
        }
    )


@pytest.fixture
def ids_mixed() -> pd.DataFrame:
    """Identifications spanning canonical and non-canonical categories."""
    return pd.DataFrame(
        {
            "category": ["CDS", "CDS", "UTR5", "Substitution", "Frameshift", "ncRNA"],
            "Sequence": ["SEQ1", "SEQ2", "SEQ3", "SEQ4", "SEQ5", "SEQ6"],
        }
    )


@pytest.fixture
def ids_overlap() -> pd.DataFrame:
    """Identifications where a Sequence appears in two categories (edge case)."""
    return pd.DataFrame(
        {
            "category": ["CDS", "UTR5", "UTR5"],
            "Sequence": ["SHARED", "SHARED", "UNIQUE"],
        }
    )


def test_category_breakdown_counts_distinct_sequences_per_run_and_category() -> None:
    ids_a = pd.DataFrame({"category": ["CDS", "CDS", "UTR5"], "Sequence": ["S1", "S1", "S2"]})
    ids_b = pd.DataFrame({"category": ["CDS"], "Sequence": ["S3"]})
    run_map = {("A375", "DDA"): ids_a, ("A375", "DIA"): ids_b}
    result = category_breakdown(run_map)
    assert set(result.columns) == {"target", "modality", "category", "n_peptides"}
    cds_dda = result[(result["target"] == "A375") & (result["modality"] == "DDA") & (result["category"] == "CDS")]
    assert cds_dda["n_peptides"].iloc[0] == 1
    utr_dda = result[(result["target"] == "A375") & (result["modality"] == "DDA") & (result["category"] == "UTR5")]
    assert utr_dda["n_peptides"].iloc[0] == 1
    cds_dia = result[(result["target"] == "A375") & (result["modality"] == "DIA") & (result["category"] == "CDS")]
    assert cds_dia["n_peptides"].iloc[0] == 1


def test_category_breakdown_same_sequence_two_categories_counted_once_per_category(ids_overlap: pd.DataFrame) -> None:
    result = category_breakdown({("T", "M"): ids_overlap})
    utr = result[result["category"] == "UTR5"]["n_peptides"].iloc[0]
    cds = result[result["category"] == "CDS"]["n_peptides"].iloc[0]
    assert utr == 2
    assert cds == 1


def test_canonical_gain_separates_cds_from_non_cds(ids_mixed: pd.DataFrame) -> None:
    result = canonical_gain(ids_mixed)
    assert set(result.columns) == {"canonical", "gain"}
    assert result["canonical"].iloc[0] == 2
    assert result["gain"].iloc[0] == 4


def test_canonical_gain_zero_gain_when_all_cds(ids_cds: pd.DataFrame) -> None:
    result = canonical_gain(ids_cds)
    assert result["canonical"].iloc[0] == 2
    assert result["gain"].iloc[0] == 0


def test_variant_peptides_returns_substitution_and_frameshift_only(ids_mixed: pd.DataFrame) -> None:
    result = variant_peptides(ids_mixed)
    assert set(result["category"].unique()) == {"Substitution", "Frameshift"}
    assert len(result) == 2


def test_variant_peptides_empty_when_none_present(ids_cds: pd.DataFrame) -> None:
    result = variant_peptides(ids_cds)
    assert len(result) == 0


def test_dda_vs_dia_counts_overlap_and_exclusive() -> None:
    dda = pd.DataFrame({"category": ["CDS", "CDS", "UTR5"], "Sequence": ["S1", "S2", "S3"]})
    dia = pd.DataFrame({"category": ["CDS", "CDS", "UTR5"], "Sequence": ["S2", "S4", "S3"]})
    result = dda_vs_dia(dda, dia)
    assert set(result.columns) == {"category", "dda_only", "dia_only", "both"}
    cds = result[result["category"] == "CDS"].iloc[0]
    # S1 in dda only, S4 in dia only, S2 in both
    assert cds["dda_only"] == 1
    assert cds["dia_only"] == 1
    assert cds["both"] == 1
    utr = result[result["category"] == "UTR5"].iloc[0]
    # S3 in both
    assert utr["dda_only"] == 0
    assert utr["dia_only"] == 0
    assert utr["both"] == 1


def test_dda_vs_dia_sequence_in_two_categories_handled_per_category() -> None:
    # A sequence that appears in CDS in DDA and UTR5 in DIA should not cross-pollinate.
    dda = pd.DataFrame({"category": ["CDS"], "Sequence": ["SHARED"]})
    dia = pd.DataFrame({"category": ["UTR5"], "Sequence": ["SHARED"]})
    result = dda_vs_dia(dda, dia)
    cds = result[result["category"] == "CDS"].iloc[0]
    assert cds["dda_only"] == 1
    assert cds["both"] == 0
    utr = result[result["category"] == "UTR5"].iloc[0]
    assert utr["dia_only"] == 1
    assert utr["both"] == 0


def test_main_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Smoke-test the CLI: one gzipped pep file is discovered, tables are written."""
    prism_subdir = tmp_path / "prism" / "a375_dda"
    prism_subdir.mkdir(parents=True)

    # Write a tiny valid pep.csv.gz
    csv_content = "Peptide,Annotation,Decoy,Q,Sequence,CategoryInfo,ModSequence,Genome\n"
    csv_content += "PEP1,CDS,T,0.005,SEQ1,,PEP1,h.ens110\n"
    csv_content += "PEP2,Unknown,T,0.005,SEQ2,,PEP2,h.ens110\n"
    csv_content += "PEP3,CDS,D,0.005,SEQ3,,PEP3,h.ens110\n"
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(csv_content.encode())
    (prism_subdir / "sample.pep.csv.gz").write_bytes(buf.getvalue())

    tables_dir = tmp_path / "tables"
    monkeypatch.setattr(prism_data, "PRISM_DIR", tmp_path / "prism")
    monkeypatch.setattr(prism_data, "TABLES_DIR", tables_dir)

    runner = CliRunner()
    result = runner.invoke(app, ["--prism-dir", str(tmp_path / "prism"), "--tables-dir", str(tables_dir)])
    assert result.exit_code == 0, result.output

    assert (tables_dir / "category_breakdown.tsv").exists()
    assert (tables_dir / "canonical_gain.tsv").exists()
    assert (tables_dir / "variant_peptides.tsv").exists()
    assert (tables_dir / "a375_dda_vs_dia.tsv").exists()


def test_infer_target_modality_parses_and_fails_loud() -> None:
    assert _infer_target_modality("a375_dda") == ("A375", "DDA")
    assert _infer_target_modality("plasma_dda") == ("plasma", "DDA")
    assert _infer_target_modality("a375_dia") == ("A375", "DIA")
    with pytest.raises(ValueError, match="modality"):
        _infer_target_modality("a375_wgs")
    with pytest.raises(ValueError, match="target"):
        _infer_target_modality("hela_dda")
