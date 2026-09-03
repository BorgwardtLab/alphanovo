from pathlib import Path

import pytest

from experiments.benchmark.digest_profile import analyse_digest_profile, classify_delta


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
