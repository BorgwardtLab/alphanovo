"""Load the recorded Figure 6 DIA example and draw it with shared spectrum utilities."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from alphanovo.utils.figures.spectra import draw_evidence as draw_extraction
from experiments.dark_immunopeptidome.data import EXAMPLE_PEPTIDE


def load_evidence(evidence_dir: Path) -> dict:
    """Read the recorded DIA extraction once for the assembled figure."""
    receipt = json.loads((evidence_dir / "ilwp_dia_receipt.json").read_text())
    selected = pd.read_parquet(evidence_dir / "selected_report.parquet").iloc[0]
    return {
        "fragments": pd.read_csv(evidence_dir / "ilwp_dia_fragments.csv"),
        "xic": pd.read_csv(evidence_dir / "ilwp_dia_xic.csv"),
        "pep": selected.PEP,
        "correlation": receipt["mirror_pearson"],
    }


def draw_evidence(axes: dict[str, plt.Axes], evidence: dict, layout: dict) -> None:
    """Draw mirrored DIA intensities, fragment mass errors and elution profiles."""
    draw_extraction(
        axes,
        evidence["fragments"],
        evidence["xic"],
        EXAMPLE_PEPTIDE,
        f"ABL1 intORF DIA evidence\nPEP {evidence['pep']:.0e}; r = {evidence['correlation']:.2f}",
        layout,
    )
    axes["xic"].set_title("fragment elution")
    axes["xic"].tick_params(axis="x", labelrotation=45)
