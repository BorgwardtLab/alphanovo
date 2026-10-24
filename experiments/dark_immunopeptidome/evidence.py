"""Load the recorded Figure 6 DIA example and draw it with shared spectrum utilities."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from alphanovo.utils.figures.spectra import draw_chromatograms, draw_mass_errors, draw_mirror, prepare_mirror
from experiments.dark_immunopeptidome.data import EXAMPLE_PEPTIDE


def load_evidence(evidence_dir: Path) -> dict:
    """Read the recorded DIA extraction once for the assembled figure."""
    fragments = pd.read_csv(evidence_dir / "ilwp_dia_fragments.csv")
    receipt = json.loads((evidence_dir / "ilwp_dia_receipt.json").read_text())
    selected = pd.read_parquet(evidence_dir / "selected_report.parquet").iloc[0]
    return {
        "fragments": fragments,
        "mirror": prepare_mirror(fragments),
        "xic": pd.read_csv(evidence_dir / "ilwp_dia_xic.csv").loc[:, ["rt_min", *fragments.fragment]],
        "pep": selected.PEP,
        "correlation": receipt["mirror_pearson"],
    }


def draw_evidence(axes: dict[str, plt.Axes], evidence: dict, layout: dict) -> None:
    """Draw mirrored DIA intensities, fragment mass errors and elution profiles."""
    mirror, ppm, xic = (axes[name] for name in ("mirror", "ppm", "xic"))
    draw_mirror(mirror, evidence["mirror"], EXAMPLE_PEPTIDE, layout["fragment_label_offsets_pt"])
    mirror.annotate("DIA", (0.02, 0.98), xycoords="axes fraction", ha="left", va="top")
    mirror.annotate(
        "AlphaPeptDeep predicted",
        (0.98, 0.03),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
    )
    mirror.set_title(f"ABL1 intORF DIA evidence\nPEP {evidence['pep']:.0e}; r = {evidence['correlation']:.2f}")
    mirror.tick_params(labelbottom=False)
    draw_mass_errors(ppm, evidence["fragments"], mirror.get_xlim())
    draw_chromatograms(xic, evidence["xic"], evidence["fragments"], layout["xic_legend"])
    xic.set_title("fragment elution")
    xic.tick_params(axis="x", labelrotation=45)
