from pathlib import Path

import pandas as pd
import pytest
from matplotlib import pyplot as plt

from experiments.plasma.panels.panel_style import (
    CANONICAL_COLOR,
    IG_PUBLIC_COLOR,
    UNASSIGNED_COLOR,
    VARIANT_COLOR,
)
from experiments.plasma.panels.plasma_origin_flow import (
    AlphaNovoFlow,
    draw_alphanovo_flow,
    load_alphanovo_flow,
)
from experiments.plasma.plasma_config import PERSONAL_ORIGINS_DIRECTORY


def _write_flow_tables(data_root: Path) -> None:
    pd.DataFrame(
        [
            {"peptide": "PEPTIDEI", "appended_to_extended_fasta": True, "confirmed": False},
            {"peptide": "PEPTIDEL", "appended_to_extended_fasta": False, "confirmed": True},
            {"peptide": "CANONICAL", "appended_to_extended_fasta": False, "confirmed": True},
            {"peptide": "VARIANT", "appended_to_extended_fasta": True, "confirmed": True},
            {"peptide": "NOVEL", "appended_to_extended_fasta": True, "confirmed": False},
        ]
    ).to_csv(data_root / "peptide_confirmations.tsv", sep="\t", index=False)
    origin_dir = data_root / PERSONAL_ORIGINS_DIRECTORY
    origin_dir.mkdir()
    pd.DataFrame(
        [
            {"peptide": "PEPTIDEL", "origin": "IG", "sharing": "public"},
            {"peptide": "CANONICAL", "origin": "CDS", "sharing": "shared_reference"},
            {"peptide": "VARIANT", "origin": "CDS_variant", "sharing": "public"},
        ]
    ).to_csv(origin_dir / "peptide_origins.tsv", sep="\t", index=False)


def test_load_alphanovo_flow_collapses_il_and_conserves_each_stage(tmp_path: Path) -> None:
    _write_flow_tables(tmp_path)

    flow = load_alphanovo_flow(tmp_path)

    assert flow.total == 4
    assert flow.appended == 3
    assert flow.confirmed == 3
    assert flow.appended_confirmed == 2
    assert flow.appended_unconfirmed == 1
    assert flow.not_appended_confirmed == 1
    assert flow.not_appended_unconfirmed == 0
    assert {label: count for label, count, _ in flow.origins} == {
        "Canonical reference": 1,
        "IG public": 1,
        "IG private": 0,
        "Unassigned": 0,
    }
    # The CDS-variant peptide is disclosed as omitted instead of breaking the conservation check,
    # and public and private are one disclosure row rather than two.
    assert flow.omitted == 1
    assert {label: count for label, count, _ in flow.omitted_origins} == {"CDS variant": 1}


def test_load_alphanovo_flow_rejects_stratum_that_is_neither_drawn_nor_omitted(tmp_path: Path) -> None:
    _write_flow_tables(tmp_path)
    origin_path = tmp_path / PERSONAL_ORIGINS_DIRECTORY / "peptide_origins.tsv"
    origins = pd.read_csv(origin_path, sep="\t")
    origins.loc[origins["peptide"] == "VARIANT", "origin"] = "dark_proteome"
    origins.to_csv(origin_path, sep="\t", index=False)

    with pytest.raises(ValueError, match="unrecognised confirmed-origin strata"):
        load_alphanovo_flow(tmp_path)


def test_a_confirmed_peptide_with_no_origin_narrows_the_ribbons_not_the_confirmation(tmp_path: Path) -> None:
    """The two gates differ: origins come from the combined search, confirmation from a donor run.

    A confirmed peptide the origin table never assigned is counted as confirmed and left out of
    the origin split, which is what `assigned` is for.
    """
    _write_flow_tables(tmp_path)
    origin_path = tmp_path / PERSONAL_ORIGINS_DIRECTORY / "peptide_origins.tsv"
    origins = pd.read_csv(origin_path, sep="\t")
    origins[origins["peptide"] != "CANONICAL"].to_csv(origin_path, sep="\t", index=False)

    flow = load_alphanovo_flow(tmp_path)

    assert flow.confirmed == 3
    assert flow.assigned == 2
    assert {label: count for label, count, _ in flow.origins}["Canonical reference"] == 0


def test_alphanovo_flow_draws_stage_totals_and_discloses_omitted_strata() -> None:
    flow = AlphaNovoFlow(
        appended_confirmed=40,
        appended_unconfirmed=50,
        not_appended_confirmed=2,
        not_appended_unconfirmed=8,
        origins=(
            ("Canonical reference", 2, CANONICAL_COLOR),
            ("IG public", 10, IG_PUBLIC_COLOR),
            ("Unassigned", 28, UNASSIGNED_COLOR),
        ),
        omitted_origins=(("CDS variant", 2, VARIANT_COLOR),),
        assigned=42,
    )
    figure, axis = plt.subplots()
    try:
        draw_alphanovo_flow(axis, flow)
        rendered = [text.get_text() for text in axis.texts]
        labels = set(rendered)
        assert "100 AlphaNovo DDA peptides" in labels
        assert "90\nappended" in labels
        assert "42\nconfirmed" in labels
        assert "Canonical FASTA screen" in labels
        assert "Paired DIA search\nQ ≤ 0.01" in labels
        assert "CDS variant" not in labels
        assert any("2 CDS-variant peptides omitted" in text for text in rendered)
        # The unconfirmed branch stops at the confirmation column, so its count is stated once.
        assert rendered.count("58\nnot confirmed") == 1
    finally:
        plt.close(figure)
