"""oxa_variant_localization.py.

Single-residue localization of the OXA-48 / OXA-162 Thr<->Ala variant directly from
AlphaNovo de novo spectra (janko carbapenemase DDA). For each spectrum the called
sequence is tested against the alternative-residue hypothesis, and only the fragment
ions that *span* the variant position discriminate them (their masses differ by
Thr-Ala = 30 Da). This is mass-based, so it uses no fragment-intensity predictor and
runs in the main alphanovo environment.

Writes ``plots/oxa_variant_localization.png`` next to this script.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from alphanovo.utils.spectrum_mirror import extract_experimental_peaks, localize_variant, theoretical_by_ions

HDF_DIR = Path("/fs/pool/pool-mann-projects/Peter/PeTr_Janko/mzML_DDA/alphanovo_inference/hdf")
FILE_STEM = "20251030_OA2_Eno14_22p4min_JBMR_Janko_DDA_"
PLOT_DIR = Path(__file__).resolve().parent / "plots"
TOLERANCE_PPM = 15.0

# (well, spec_idx, called, called_name, alternative, alternative_name, variant_position, isolate)
CASES = [
    ("A12", 10695, "TGYSARIEPK", "Ala (OXA-162)", "TGYSTRIEPK", "Thr (OXA-48)", 5, "MMC-K-0266"),
    ("C12", 7975, "AKTGYSTRIEPK", "Thr (OXA-48)", "AKTGYSARIEPK", "Ala (OXA-162)", 7, "MMC-K-0051"),
]
CALLED_COLOR, ALT_COLOR, BACKBONE_COLOR = "#2ca02c", "#d62728", "#4c72b0"


def plot_case(ax: Axes, case: tuple) -> None:
    """Annotate one spectrum, colouring variant-spanning ions by the residue they match."""
    well, spec_idx, called, called_name, alternative, alternative_name, var_pos, isolate = case
    exp_mz, exp_intensity = extract_experimental_peaks(str(HDF_DIR / f"{FILE_STEM}{well}.hdf"), spec_idx)
    exp_intensity = exp_intensity / exp_intensity.max()
    result = localize_variant(exp_mz, exp_intensity, called, alternative, var_pos, tolerance_ppm=TOLERANCE_PPM)

    called_ions = theoretical_by_ions(called)
    alternative_ions = theoretical_by_ions(alternative)
    n = len(called)

    def spans(series: str, index: int) -> bool:
        return index >= var_pos if series == "b" else index >= n - var_pos + 1

    def hit(mz: float) -> tuple[int | None, float | None]:
        j = int(np.argmin(np.abs(exp_mz - mz)))
        return (j, abs(exp_mz[j] - mz)) if abs(exp_mz[j] - mz) <= mz * TOLERANCE_PPM * 1e-6 else (None, None)

    ax.vlines(exp_mz, 0, exp_intensity, color="0.82", lw=0.7)
    for key, called_mz in called_ions.items():
        series, index, charge = key
        alt_mz = alternative_ions[key]
        tag = f"{series}{index}" + ("" if charge == 1 else "$^{2+}$")
        discriminating = abs(called_mz - alt_mz) > 1e-4 and spans(series, index)
        jc, dc = hit(called_mz)
        ja, da = hit(alt_mz)
        if not discriminating:
            if jc is not None:
                ax.vlines(exp_mz[jc], 0, exp_intensity[jc], color=BACKBONE_COLOR, lw=1.1)
            continue
        if jc is not None and (ja is None or dc <= da):
            ax.vlines(exp_mz[jc], 0, exp_intensity[jc], color=CALLED_COLOR, lw=1.8)
            ax.annotate(
                tag, (exp_mz[jc], exp_intensity[jc]), fontsize=6.5, color=CALLED_COLOR, ha="center", va="bottom"
            )
        elif ja is not None:
            ax.vlines(exp_mz[ja], 0, exp_intensity[ja], color=ALT_COLOR, lw=1.8)
            ax.annotate(tag, (exp_mz[ja], exp_intensity[ja]), fontsize=6.5, color=ALT_COLOR, ha="center", va="bottom")

    winner = called_name if result.supported == "called" else alternative_name
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("rel. intensity", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(
        f"{called}  [{well} / {isolate}]  residue #{var_pos}:  "
        f"spanning ions {called_name.split()[0]}={result.called_spanning_matches} vs "
        f"{alternative_name.split()[0]}={result.alternative_spanning_matches}  →  localizes to {winner}",
        fontsize=9,
    )


def main() -> None:
    """Generate the two-panel single-residue localization figure."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    for ax, case in zip(axes, CASES, strict=True):
        plot_case(ax, case)
    axes[-1].set_xlabel("m/z", fontsize=9)
    fig.legend(
        handles=[
            Line2D([0], [0], color=CALLED_COLOR, lw=2, label="matches called residue (variant-spanning)"),
            Line2D([0], [0], color=ALT_COLOR, lw=2, label="matches alternative residue"),
            Line2D([0], [0], color=BACKBONE_COLOR, lw=2, label="non-discriminating b/y"),
            Line2D([0], [0], color="0.82", lw=2, label="unannotated"),
        ],
        loc="upper center",
        ncol=2,
        fontsize=8,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        "OXA-48 / OXA-162 single-residue localization from de novo spectra (Thr<->Ala, 30 Da)",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path = PLOT_DIR / "oxa_variant_localization.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
