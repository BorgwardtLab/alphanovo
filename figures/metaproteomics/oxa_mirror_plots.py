"""oxa_mirror_plots.py.

Experimental-vs-predicted mirror plots for OXA-48 / OXA-162 β-lactamase peptides
recovered by AlphaNovo de novo sequencing on the janko carbapenemase DDA samples.

Experimental spectra are read from the AlphaNovo speclib HDFs; predicted fragment
intensities come from AlphaPeptDeep. peptdeep is an analysis-only dependency and is
not part of the package requirements, so install it into the environment before
running this script::

    uv pip install peptdeep matplotlib

Figures are written to ``figures/metaproteomics/plots/`` next to this script.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from peptdeep.pretrained_models import ModelManager

from alphanovo.utils.spectrum_mirror import extract_experimental_peaks, mirror_plot

HDF_DIR = Path("/fs/pool/pool-mann-projects/Peter/PeTr_Janko/mzML_DDA/alphanovo_inference/hdf")
FILE_STEM = "20251030_OA2_Eno14_22p4min_JBMR_Janko_DDA_"
PLOT_DIR = Path(__file__).resolve().parent / "plots"
NCE, INSTRUMENT = 28.0, "Lumos"

# (group, carbapenemase, plate well, peptide, charge, spec_idx, note)
TARGETS = [
    ("confirm", "OXA-48", "D9", "VMAAAAVLK", 2, 18200, ""),
    ("confirm", "OXA-48", "D10", "QLLNQPVEIK", 2, 29790, ""),
    ("confirm", "OXA-48", "D6", "TEPTLNTAIPGDPR", 2, 28674, ""),
    ("confirm", "OXA-48", "D10", "VLVTYFTQPQQNAESR", 2, 35421, ""),
    ("variant", "OXA-162", "A12", "AQLVTWMK", 2, 25465, "de novo variant L->M"),
    ("variant", "OXA-162", "A12", "AQLVTWLK", 2, 38586, "reference L (same sample)"),
    ("variant", "OXA-162", "A12", "AGLPTSWTAGDK", 2, 28609, "de novo variant V->A"),
    ("variant", "OXA-48", "D10", "AGLPTSWTVGDK", 2, 33429, "reference V (OXA-48)"),
]


def predict_fragments(model_manager: ModelManager, peptide: str, charge: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict b/y fragment m/z and intensities for one peptide with AlphaPeptDeep."""
    precursors = pd.DataFrame(
        {
            "sequence": [peptide],
            "mods": [""],
            "mod_sites": [""],
            "charge": [charge],
            "nce": [NCE],
            "instrument": [INSTRUMENT],
        }
    )
    result = model_manager.predict_all(precursors, predict_items=["ms2"], frag_types=["b_z1", "y_z1", "b_z2", "y_z2"])
    return result["fragment_mz_df"], result["fragment_intensity_df"]


def main() -> None:
    """Generate one mirror plot per target peptide."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    model_manager = ModelManager(mask_modloss=False, device="cpu")
    model_manager.load_installed_models()

    for group, carbapenemase, well, peptide, charge, spec_idx, note in TARGETS:
        exp_mz, exp_intensity = extract_experimental_peaks(str(HDF_DIR / f"{FILE_STEM}{well}.hdf"), spec_idx)
        if exp_mz.size == 0:
            print(f"skip {peptide} ({well} spec {spec_idx}): no experimental peaks")
            continue
        frag_mz_df, frag_intensity_df = predict_fragments(model_manager, peptide, charge)
        fig, ax = plt.subplots(figsize=(11, 5))
        _, match = mirror_plot(exp_mz, exp_intensity, frag_mz_df, frag_intensity_df, peptide, charge, ax=ax)
        ax.set_title(
            f"{peptide}  {charge}+   [{carbapenemase} {well}]  {note}\n"
            f"spectral angle = {match.spectral_angle:.2f}   "
            f"matched-intensity fraction = {match.matched_intensity_fraction:.2f}   "
            f"(NCE {NCE:.0f}, {INSTRUMENT})",
            fontsize=10,
        )
        fig.tight_layout()
        out_path = PLOT_DIR / f"{group}_{carbapenemase}_{well}_{peptide}.png"
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"{group:7} {carbapenemase:8} {well:4} {peptide:18} SA={match.spectral_angle:.2f} -> {out_path.name}")


if __name__ == "__main__":
    main()
