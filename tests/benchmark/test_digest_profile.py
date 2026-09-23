from pathlib import Path

import pandas as pd
import pytest

from experiments.benchmark.digest_profile import analyse_digest_profile, classify_delta
from experiments.benchmark.report import load_digest_profile
from experiments.benchmark.spectral_quality import validate_quality_metadata, write_quality_metadata


def _write_mgf(path: Path, peptides: list[str]) -> None:
    blocks = [
        "\n".join(["BEGIN IONS", "CHARGE=2+", f"SEQ={seq}", "110.0 10.0", "220.0 20.0", "END IONS"]) for seq in peptides
    ]
    path.write_text("\n".join(blocks) + "\n")


def test_classify_delta_names_known_mods_and_ignores_unmodified():
    assert classify_delta(79.96633) == "Phospho"
    assert classify_delta(15.99491) == "Oxidation"
    assert classify_delta(0.0) is None
    assert classify_delta(123.456) == "Other"


def test_analyse_digest_profile_counts_ptm_and_cterm(tmp_path: Path):
    mgf = tmp_path / "Test_species.mgf"
    _write_mgf(mgf, ["PEPK", "S+79.966PEPR", "PEPTIDEK", "MPEPR"])

    rows = analyse_digest_profile(mgf, sample=10, seed=0, max_read=100)

    assert {r["n_peptides"] for r in rows} == {4}
    ptm = {r["label"]: r["fraction"] for r in rows if r["kind"] == "ptm"}
    cterm = {r["label"]: r["fraction"] for r in rows if r["kind"] == "cterm"}
    assert ptm["Unmodified"] == pytest.approx(0.75)
    assert ptm["Phospho"] == pytest.approx(0.25)
    assert cterm["K"] == pytest.approx(0.5)
    assert cterm["R"] == pytest.approx(0.5)
    assert all(r["species"] == "Test_species" for r in rows)


def test_digest_profile_accepts_no_fragment_matching_without_weakening_spectral_validation(tmp_path: Path):
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    mgf = mgf_dir / "Test_species.mgf"
    _write_mgf(mgf, ["PEPK", "PEPR"])
    artifact = tmp_path / "digest_profile_five_deleaked.csv"
    pd.DataFrame(analyse_digest_profile(mgf, sample=10, seed=0, max_read=100)).to_csv(artifact, index=False)
    metadata = write_quality_metadata(artifact, mgf_dir, cell="five_deleaked", sample=10, tol=0.0, seed=0, max_read=100)

    frame = load_digest_profile(tmp_path, "five_deleaked", expected_mgf_dir=mgf_dir)

    assert frame is not None
    assert frame.loc[frame["kind"] == "cterm"].set_index("label")["fraction"].to_dict() == {"K": 0.5, "R": 0.5}
    with pytest.raises(ValueError, match="invalid analysis parameters"):
        validate_quality_metadata(metadata, mgf_dir, "five_deleaked", fragment_matching=True)
